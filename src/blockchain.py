"""
BlockShield — blockchain.py  (v2)
Tamper-Evident Threat Intelligence Ledger

Upgrades in v2
──────────────
1. Signature deduplication — identical C2 patterns within a 20-block
   window are not re-logged (prevents ledger bloat from repetitive alerts).
   High-confidence events (≥ 0.95) always bypass deduplication.

2. Federation simulation — merge_foreign_ledger() accepts an exported
   ledger from another organisation, verifies its integrity, and returns
   a deduplicated set of novel alerts.  This simulates the distributed
   threat-sharing model described in the paper without requiring a live
   network or Hyperledger node.

3. Severity band annotation — each block records which feature drove the
   highest risk contribution (for SHAP-aligned explainability in the ledger).

Run standalone demo: python src/blockchain.py
"""

import hashlib
import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional


# ─── Block ────────────────────────────────────────────────────────────────────

class Block:
    def __init__(self, index: int, alert_data: Dict[str, Any],
                 previous_hash: str, nonce: int = 0):
        self.index         = index
        self.timestamp     = datetime.now(timezone.utc).isoformat()
        self.alert_data    = alert_data
        self.previous_hash = previous_hash
        self.nonce         = nonce
        self.hash          = self._compute_hash()

    def _compute_hash(self) -> str:
        payload = json.dumps({
            'index':         self.index,
            'timestamp':     self.timestamp,
            'alert_data':    self.alert_data,
            'previous_hash': self.previous_hash,
            'nonce':         self.nonce,
        }, sort_keys=True, default=str)
        return hashlib.sha256(payload.encode()).hexdigest()

    def is_internally_valid(self) -> bool:
        return self.hash == self._compute_hash()

    def to_dict(self) -> Dict:
        return {
            'index':         self.index,
            'timestamp':     self.timestamp,
            'alert_data':    self.alert_data,
            'previous_hash': self.previous_hash,
            'nonce':         self.nonce,
            'hash':          self.hash,
        }

    @classmethod
    def from_dict(cls, data: Dict) -> 'Block':
        b = cls.__new__(cls)
        b.index         = data['index']
        b.timestamp     = data['timestamp']
        b.alert_data    = data['alert_data']
        b.previous_hash = data['previous_hash']
        b.nonce         = data['nonce']
        b.hash          = data['hash']
        return b


# ─── Ledger ───────────────────────────────────────────────────────────────────

class ThreatLedger:
    """
    Tamper-evident, deduplicated, federation-capable threat intelligence ledger.
    """

    # v2: dedup window — look back this many blocks for duplicate signatures
    DEDUP_WINDOW = 20

    def __init__(self, ledger_path: str = 'outputs/ledger/threat_ledger.json'):
        self.ledger_path = ledger_path
        self.chain: list = []
        os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
        if os.path.exists(ledger_path):
            self._load()
        else:
            self._create_genesis()

    # ── Public API ────────────────────────────────────────────────────────────

    def log_detection(
        self,
        flow_features:  Dict[str, Any],
        confidence:     float,
        model_version:  str = 'blockshield_v2',
        alert_type:     str = 'C2_DETECTION',
    ) -> Optional['Block']:
        """
        Log a detection event.
        Returns None if the event is a duplicate and not high-confidence.

        v2 privacy filter: removes IPs, MACs, raw payload.
        v2 dedup: skips if same signature hash seen in last DEDUP_WINDOW blocks
                  UNLESS confidence >= 0.95 (high-confidence always logged).
        """
        safe_features = {
            k: v for k, v in flow_features.items()
            if k not in ('src_ip', 'dst_ip', 'src_mac', 'dst_mac',
                         'payload', 'raw_packet', 'srcaddr', 'dstaddr')
        }

        sig_hash = hashlib.sha256(
            json.dumps(safe_features, sort_keys=True, default=str).encode()
        ).hexdigest()[:32]

        # v2: deduplication check
        if float(confidence) < 0.95:
            recent_sigs = [
                b.alert_data.get('signature_hash')
                for b in self.chain[-self.DEDUP_WINDOW:]
            ]
            if sig_hash in recent_sigs:
                return None  # duplicate suppressed

        # v2: identify top-contributing feature for explainability
        top_feature = _identify_top_feature(safe_features)

        alert_data = {
            'event_type':     alert_type,
            'confidence':     round(float(confidence), 6),
            'severity':       self._severity(confidence),
            'model_version':  model_version,
            'signature_hash': sig_hash,
            'top_feature':    top_feature,
            'behavioral_features': safe_features,
        }

        block = Block(
            index=len(self.chain),
            alert_data=alert_data,
            previous_hash=self.chain[-1].hash,
        )
        self.chain.append(block)
        self._save()
        return block

    def log_model_update(self, model_version: str,
                         metrics: Dict[str, float]) -> 'Block':
        block = Block(
            index=len(self.chain),
            alert_data={
                'event_type':    'MODEL_UPDATE',
                'model_version': model_version,
                'metrics':       {k: round(float(v), 6) for k, v in metrics.items()},
                'model_hash':    hashlib.sha256(model_version.encode()).hexdigest()[:32],
            },
            previous_hash=self.chain[-1].hash,
        )
        self.chain.append(block)
        self._save()
        return block

    def verify_integrity(self) -> bool:
        print(f'\n🔍  Verifying {len(self.chain)} blocks...')
        for i, block in enumerate(self.chain):
            if not block.is_internally_valid():
                print(f'  ❌  Block {i} hash mismatch — TAMPER DETECTED')
                return False
            if i > 0 and block.previous_hash != self.chain[i - 1].hash:
                print(f'  ❌  Chain break at block {i} — TAMPER DETECTED')
                return False
        print(f'  ✅  All {len(self.chain)} blocks intact')
        return True

    def merge_foreign_ledger(self, foreign_path: str) -> Dict:
        """
        v2 FEDERATION SIMULATION:
        Accept an exported ledger from another organisation.
        1. Verify the foreign ledger's own internal integrity.
        2. Extract alert blocks not already present in our chain.
        3. Return merge statistics (never auto-append — caller decides).

        This simulates cross-org threat intel sharing without a live
        distributed ledger infrastructure (future work: Hyperledger Fabric).
        """
        if not os.path.exists(foreign_path):
            return {'status': 'ERROR', 'reason': f'File not found: {foreign_path}'}

        try:
            with open(foreign_path) as fh:
                data = json.load(fh)
        except json.JSONDecodeError as e:
            return {'status': 'ERROR', 'reason': f'Invalid JSON: {e}'}

        foreign_blocks = [Block.from_dict(b) for b in data.get('blocks', [])]

        # Integrity check on foreign chain
        for i, block in enumerate(foreign_blocks):
            if not block.is_internally_valid():
                return {
                    'status': 'REJECTED',
                    'reason': f'Foreign chain tampered at block {i}',
                    'foreign_blocks': len(foreign_blocks),
                }
            if i > 0 and block.previous_hash != foreign_blocks[i-1].hash:
                return {
                    'status': 'REJECTED',
                    'reason': f'Foreign chain linkage broken at block {i}',
                    'foreign_blocks': len(foreign_blocks),
                }

        # Deduplicate against our chain
        our_sigs = {
            b.alert_data.get('signature_hash')
            for b in self.chain
        }
        new_alerts = [
            b.to_dict() for b in foreign_blocks[1:]  # skip genesis
            if b.alert_data.get('event_type') == 'C2_DETECTION'
            and b.alert_data.get('signature_hash') not in our_sigs
        ]

        return {
            'status':              'ACCEPTED',
            'foreign_blocks':      len(foreign_blocks),
            'new_unique_alerts':   len(new_alerts),
            'duplicate_suppressed': (
                sum(1 for b in foreign_blocks[1:]
                    if b.alert_data.get('event_type') == 'C2_DETECTION')
                - len(new_alerts)
            ),
            'new_alerts':          new_alerts,
        }

    def stats(self) -> Dict:
        detections = [b for b in self.chain[1:]
                      if b.alert_data.get('event_type') == 'C2_DETECTION']
        high_conf  = [b for b in detections
                      if b.alert_data.get('confidence', 0) >= 0.90]
        return {
            'chain_length':           len(self.chain),
            'total_detections':       len(detections),
            'high_confidence_alerts': len(high_conf),
            'genesis_hash':           self.chain[0].hash[:16] + '...',
            'latest_hash':            self.chain[-1].hash[:16] + '...',
        }

    def recent_alerts(self, n: int = 10) -> list:
        return [
            b.to_dict() for b in self.chain[1:]
            if b.alert_data.get('event_type') == 'C2_DETECTION'
        ][-n:]

    def export(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        payload = {
            'system':      'BlockShield Threat Intelligence Ledger v2.0',
            'exported_at': datetime.now(timezone.utc).isoformat(),
            'blocks':      [b.to_dict() for b in self.chain],
        }
        with open(path, 'w') as fh:
            json.dump(payload, fh, indent=2)
        print(f'  ✅  Ledger exported → {path}  ({len(self.chain)} blocks)')

    # ── Private helpers ───────────────────────────────────────────────────────

    @staticmethod
    def _severity(confidence: float) -> str:
        if confidence >= 0.95: return 'CRITICAL'
        if confidence >= 0.85: return 'HIGH'
        if confidence >= 0.70: return 'MEDIUM'
        return 'LOW'

    def _create_genesis(self):
        g = Block(
            index=0,
            alert_data={
                'event_type': 'GENESIS',
                'system':     'BlockShield v2.0',
                'features':   '53 behavioral features',
            },
            previous_hash='0' * 64,
        )
        self.chain.append(g)
        self._save()
        print(f'  🔗  Ledger initialised | genesis: {g.hash[:20]}...')

    def _save(self):
        with open(self.ledger_path, 'w') as fh:
            json.dump({'chain': [b.to_dict() for b in self.chain]}, fh, indent=2)

    def _load(self):
        try:
            with open(self.ledger_path) as fh:
                data = json.load(fh)
            self.chain = [Block.from_dict(b) for b in data['chain']]
            print(f'  🔗  Loaded ledger: {len(self.chain)} blocks')
        except Exception as e:
            print(f'  ⚠  Could not load ledger ({e}) — starting fresh')
            self.chain = []
            self._create_genesis()


# ─── Helper ───────────────────────────────────────────────────────────────────

def _identify_top_feature(features: Dict[str, Any]) -> str:
    """
    Identify the highest-value risk feature for ledger annotation.
    Maps to a human-readable explanation of why this alert was raised.
    """
    candidates = {
        'beacon_cloud_interaction': features.get('beacon_cloud_interaction', 0),
        'beaconing_score':          features.get('beaconing_score', 0),
        'tls_behavioral_score':     features.get('tls_behavioral_score', 0),
        'payload_asymmetry':        min(float(features.get('payload_asymmetry', 0)), 1.0),
        'is_dns_port':              float(features.get('is_dns_port', 0)),
        'is_irc_port':              float(features.get('is_irc_port', 0)),
        'idle_connection':          float(features.get('idle_connection', 0)),
        'short_flow_flag':          float(features.get('short_flow_flag', 0)),
        'flow_symmetry_score':      features.get('flow_symmetry_score', 0),
    }
    return max(candidates, key=candidates.get)


# ─── Demo ─────────────────────────────────────────────────────────────────────

def run_demo():
    print('=' * 58)
    print(' BlockShield v2 — Blockchain Demo')
    print('=' * 58)

    ledger = ThreatLedger()

    # Model update event
    b = ledger.log_model_update(
        'blockshield_v2_ensemble',
        {'accuracy': 0.9917, 'f1': 0.9847, 'roc_auc': 0.9996,
         'n_features': 53, 'n_models': 3}
    )
    print(f'  📦 Block #{b.index}  MODEL_UPDATE  hash:{b.hash[:14]}...')

    # Sample detections
    samples = [
        ({'beaconing_score': 0.93, 'is_cloud_port': 1, 'beacon_cloud_interaction': 0.93,
          'payload_asymmetry': 0.04, 'dst_port': 443, 'c2_risk_score': 0.88,
          'flow_symmetry_score': 0.82, 'tls_behavioral_score': 0.65}, 0.97, 'C2_DETECTION'),
        ({'beaconing_score': 0.87, 'is_encrypted_port': 1, 'idle_connection': 1,
          'dst_port': 443, 'c2_risk_score': 0.76, 'short_flow_flag': 1,
          'flow_symmetry_score': 0.78, 'tls_behavioral_score': 0.61}, 0.89, 'C2_DETECTION'),
        # This is a duplicate of the first alert — should be suppressed
        ({'beaconing_score': 0.93, 'is_cloud_port': 1, 'beacon_cloud_interaction': 0.93,
          'payload_asymmetry': 0.04, 'dst_port': 443, 'c2_risk_score': 0.88,
          'flow_symmetry_score': 0.82, 'tls_behavioral_score': 0.65}, 0.91, 'C2_DETECTION'),
        ({'beaconing_score': 0.44, 'is_dns_port': 1, 'dst_port': 53,
          'c2_risk_score': 0.55, 'short_flow_flag': 1}, 0.72, 'DNS_ANOMALY'),
    ]

    n_suppressed = 0
    for feat, conf, atype in samples:
        b = ledger.log_detection(feat, conf, alert_type=atype)
        if b is None:
            n_suppressed += 1
            print(f'  🔕 Duplicate alert SUPPRESSED (dedup window)')
        else:
            print(f'  📦 Block #{b.index}  {atype:<16} '
                  f'conf={conf:.2f}  sev={b.alert_data["severity"]:<8} '
                  f'top_feat={b.alert_data["top_feature"]} '
                  f'hash:{b.hash[:12]}...')

    print(f'\n  Deduplication: {n_suppressed} alert(s) suppressed')

    # Verify integrity
    valid = ledger.verify_integrity()

    # Tamper demo
    print('\n🔴  Tamper demo...')
    target_block = ledger.chain[2]
    orig = target_block.alert_data.get('confidence', 0.97)
    print(f"  Modifying Block #{target_block.index} confidence...")
    target_block.alert_data['confidence'] = 0.001
    after = ledger.verify_integrity()
    ledger.chain[1].alert_data['confidence'] = orig
    print(f'  Tamper detected: {not after}  ← should be True')

    # Export
    os.makedirs('outputs/ledger', exist_ok=True)
    ledger.export('outputs/ledger/shareable_threat_intel.json')

    # Federation simulation demo
    print('\n🌐  Federation demo — merging foreign ledger...')
    # Create a mock "foreign" organisation ledger
    foreign_ledger = ThreatLedger('outputs/ledger/foreign_org_ledger.json')
    foreign_ledger.log_detection(
        {'beaconing_score': 0.91, 'is_cloud_port': 1, 'dst_port': 8080,
         'c2_risk_score': 0.85, 'tls_behavioral_score': 0.60},
        confidence=0.94, alert_type='C2_DETECTION'
    )
    foreign_ledger.export('outputs/ledger/foreign_org_export.json')

    merge_result = ledger.merge_foreign_ledger('outputs/ledger/foreign_org_export.json')
    print(f'  Federation merge: {merge_result["status"]}')
    print(f'  Foreign blocks: {merge_result.get("foreign_blocks", 0)}')
    print(f'  New unique alerts: {merge_result.get("new_unique_alerts", 0)}')
    print(f'  Duplicates suppressed: {merge_result.get("duplicate_suppressed", 0)}')

    print('\n  Stats:', ledger.stats())
    print('\n▶  Next: python src/adversarial_eval.py')


if __name__ == '__main__':
    run_demo()
