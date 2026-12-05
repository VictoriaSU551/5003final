"""Test the feature changes using tiny plans without loading any checkpoint."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_bridge_inference import operator_plans, terminal_join


class OperatorCardsTest(unittest.TestCase):
    def test_midpoint_is_computed_at_nodes_before_deriving_parent_features(self):
        def node(name, pg, children):
            return Obj(plan_parameters=Obj(op_name=name, est_card=pg, dd_est_card=-1), children=children)

        plan = node("Hash Join", 81, [node("Seq Scan", 1, []), node("Seq Scan", 4, [])])
        entries = [
            ("root", "Hash Join", 81, 16, 324),
            ("root/0", "Seq Scan", 1, 9, 1),
            ("root/1", "Seq Scan", 4, 36, 1),
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cards.csv"
            with path.open("w", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerow(("plan_index", "query_id", "node_path", "op_name", "pg_est_card",
                                 "dd_est_card", "dd_est_children_card"))
                writer.writerows((0, 19, *record) for record in entries)
            local, fused, count = operator_plans([plan], {0: {"query_id": 19}}, path)
        self.assertEqual(count, 3)
        self.assertEqual(local[0].plan_parameters.dd_est_children_card, 324)
        self.assertEqual(fused[0].plan_parameters.dd_est_card, 36)
        self.assertEqual(fused[0].plan_parameters.dd_est_children_card, 3 * 12)
        self.assertEqual(plan.plan_parameters.dd_est_card, -1)

    def test_parallel_gather_is_excluded_from_the_direct_terminal_join_analysis(self):
        root = Obj(op_name="Aggregate", workers_planned=0, output_columns=[Obj(aggregation="COUNT", columns=[])])
        gather = Obj(op_name="Gather", workers_planned=2)
        self.assertIsNone(terminal_join(Obj(plan_parameters=root, children=[Obj(plan_parameters=gather)])))


if __name__ == "__main__":
    unittest.main()
