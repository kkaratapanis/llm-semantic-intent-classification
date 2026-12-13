from pathlib import Path
import argparse
from .runner import reproduce, verify_results

p=argparse.ArgumentParser(description="BANKING77 semantic representation experiments")
p.add_argument("mode",choices=["verify","reproduce"])
p.add_argument("--work-dir",type=Path,default=Path("work"))
p.add_argument("--historical-train-embeddings",type=Path,help="Original private Phase 4 embeddings.npz (optional, hash verified)")
p.add_argument("--historical-test-embeddings",type=Path,help="Original private Phase 5 test_embeddings.npz (optional, hash verified)")
p.add_argument("--audit-tuning",action="store_true",help="Rerun training-only selection for audit; do not change frozen parameters")
a=p.parse_args()
if a.mode=="verify": verify_results()
else: reproduce(a.work_dir,a.historical_train_embeddings,a.historical_test_embeddings,a.audit_tuning)
