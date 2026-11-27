import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tracking_crops import _frame_options, radial_candidates, select_sequence


class TrackingCropsTest(unittest.TestCase):
    def test_diagonals_keep_the_radius_and_the_existing_tiles(self):
        row = dict(end_datetime=pd.Timestamp("2026-03-16"), tile_offset_x=300, tile_offset_y=90,
                   tile_folder="16-03-2026_0000_300_90", is_positive=1)
        candidates = pd.DataFrame([row])
        original = radial_candidates(candidates, 80, 1290, 420, 224)
        extra = radial_candidates(candidates, 80, 1290, 420, 224, 8)
        pd.testing.assert_frame_equal(extra.iloc[:5], original)
        self.assertEqual(set(zip(extra.tile_offset_x[5:], extra.tile_offset_y[5:])),
                         {(243, 33), (357, 33), (243, 147), (357, 147)})
        self.assertTrue(extra.tile_folder.is_unique)

    def test_history_can_keep_an_isolated_candidate_and_resets_after_gap(self):
        candidates, tracking = [], []
        for step, points in [(0, (100, 101, 100)), (1, (55, 56, 101)), (3, (55, 56, 101))]:
            for role, x in zip(('center', 'east', 'south'), points):
                name = f'{step}_{role}'
                candidates.append(dict(end_datetime=pd.Timestamp('2020-01-01') + pd.Timedelta(minutes=5*step),
                                       crop_role=role, is_positive=1, tile_folder=name))
                tracking.append(dict(path=name, pred_x_global=x, pred_y_global=100, pred_x=100, pred_y=100))
        c, t = pd.DataFrame(candidates), pd.DataFrame(tracking)
        result = select_sequence(c, t, 224, 'history')
        self.assertEqual(result.crop_role.iloc[1], 'south')
        self.assertEqual(result.support.iloc[1], 1)
        self.assertEqual(result.selection.iloc[2], 'history_start')
        self.assertIn(result.pred_x_global.iloc[2], (55, 56))
        pd.testing.assert_frame_equal(select_sequence(c.iloc[:6], t.iloc[:6], 224, 'history'), result.iloc[:2])

    def test_geometry_and_edge_deduplication(self):
        row = dict(end_datetime=pd.Timestamp("2026-03-16"), tile_offset_x=0, tile_offset_y=0,
                   tile_folder="16-03-2026_0000_0_0", is_positive=1)
        result = radial_candidates(pd.DataFrame([row]), 80, 1290, 420, 224)
        self.assertEqual(set(result.crop_role), {"center", "east", "south"})
        self.assertTrue(result.tile_folder.is_unique)

    def test_consensus_medoid_and_fallback(self):
        group = pd.DataFrame({"crop_role": ["center", "south", "west", "east"],
                              "pred_x_global": [35, 190, 180, 195], "pred_y_global": 215,
                              "pred_x": [35, 110, 50, 215], "pred_y": 115})
        ids, _, costs, support = _frame_options(group, 224, 20)
        self.assertEqual((ids[costs.argmin()], support), (1, 3))
        self.assertEqual(_frame_options(group.iloc[:2], 224, 20)[3], 1)

    def test_chain_cannot_get_three_votes(self):
        group = pd.DataFrame({"crop_role": ["center", "east", "south"],
                              "pred_x_global": [100, 119, 138], "pred_y_global": 110,
                              "pred_x": [110, 35, 138], "pred_y": 110})
        _, _, _, support = _frame_options(group, 224, 20)
        self.assertEqual(support, 2)

    def test_negatives_do_not_vote(self):
        group = pd.DataFrame(dict(end_datetime=[pd.Timestamp("2020-01-01")],
                                  tile_folder=[""], is_positive=[0], crop_role=["center"]))
        result = select_sequence(group, pd.DataFrame(columns=["path"]), 224)
        self.assertEqual(result.selection.tolist(), ["negative"])

    def test_temporal_fallback_needs_two_anchors(self):
        rows, preds = [], []
        for step, positions in enumerate([(10, 100), (100, 101), (10, 102), (102, 103), (10, 104)]):
            for role, x in zip(['center', 'east'], positions):
                name = f'{step}_{role}'
                rows.append(dict(end_datetime=pd.Timestamp('2020-01-01') + pd.Timedelta(minutes=5*step),
                                 crop_role=role, is_positive=1, tile_folder=name))
                preds.append(dict(path=name, pred_x_global=x, pred_y_global=100, pred_x=100, pred_y=100))
        result = select_sequence(pd.DataFrame(rows), pd.DataFrame(preds), 224)
        self.assertEqual(result.selection.iloc[2], 'temporal_fallback')
        self.assertEqual(result.crop_role.iloc[[0, 2, 4]].tolist(), ['center', 'east', 'center'])
