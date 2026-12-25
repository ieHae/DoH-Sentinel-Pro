import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np
from sklearn.metrics import f1_score

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from pro.build_operational_metrics import build, sha256_file


class OperationalMetricArtifactTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=pathlib.Path(self.temp.name)
        self.result_path=self.root/"RESULT.json"
        self.prediction_path=self.root/"test_outputs.npz"
        self.y_true=np.asarray([0,0,1,1,2,2],dtype=np.int8)
        self.y_pred=np.asarray([0,1,1,2,2,0],dtype=np.int8)
        self.unknown=np.asarray([False,True,False,False,True,False])
        self.identity=np.asarray(["a","b","c","d","e","f"])
        self._write_inputs()

    def tearDown(self):
        self.temp.cleanup()

    def _write_inputs(self, duplicate=False, raw_accuracy=None):
        identity=self.identity.copy()
        if duplicate: identity[-1]=identity[0]
        np.savez_compressed(self.prediction_path,y_true=self.y_true,y_pred=self.y_pred,
                            unknown=self.unknown,identity=identity)
        correct=float((self.y_true==self.y_pred).mean())
        raw_macro=float(f1_score(self.y_true,self.y_pred,average="macro",zero_division=0))
        result={"run_id":"fixture-run","protocol":{"classes":["Non-DoH","Benign DoH","Malicious DoH"],"test_used_for_selection":False},
                "metrics":{"n":len(self.y_true),"accuracy":correct if raw_accuracy is None else raw_accuracy,
                            "macro_f1":raw_macro}}
        self.result_path.write_text(json.dumps(result),encoding="utf-8")

    def test_derived_metrics_hash_sources_and_count_unknown_as_error(self):
        result=build(self.result_path,self.prediction_path)
        decision=result["decision_metrics_unknown_as_error"]
        self.assertEqual(result["run_id"],"fixture-run")
        self.assertEqual(result["test_rows"],6)
        self.assertFalse(result["test_used_for_selection"])
        self.assertEqual(decision["unknown_count"],2)
        self.assertAlmostEqual(decision["accuracy"],2/6)
        self.assertTrue(decision["unknown_as_error"])
        self.assertEqual(result["provenance"]["result_json_sha256"],sha256_file(self.result_path))
        self.assertEqual(result["provenance"]["test_outputs_npz_sha256"],sha256_file(self.prediction_path))

    def test_raw_metrics_must_match_preserved_result_artifact(self):
        self._write_inputs(raw_accuracy=0.0)
        with self.assertRaisesRegex(ValueError,"Raw accuracy"):
            build(self.result_path,self.prediction_path)

    def test_duplicate_test_identity_is_rejected(self):
        self._write_inputs(duplicate=True)
        with self.assertRaisesRegex(ValueError,"duplicates"):
            build(self.result_path,self.prediction_path)

    def test_row_count_must_match_result_artifact(self):
        data=json.loads(self.result_path.read_text(encoding="utf-8"));data["metrics"]["n"]=7
        self.result_path.write_text(json.dumps(data),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"row count"):
            build(self.result_path,self.prediction_path)


if __name__=="__main__":
    unittest.main()
