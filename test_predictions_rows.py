"""Each table gets the contract and declarer that were predicted for it, also in a game with several sections."""
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import polars as pl

import acbl_session_predictions as predictions

CONTRACTS = ['3NN', '4SS', '2HE', '5DW']


class SeveralSectionsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.models = pathlib.Path(folder.name)
        self.classes = {'Pct_NS': [], 'Contract': CONTRACTS, 'Declarer_Direction': ['N', 'S', 'E', 'W']}
        for target, classes in self.classes.items():
            (self.models / f'acbl_club_predicted_{target.lower()}_torch_model_schema.json').write_text(
                json.dumps({'class_to_idx': {name: i for i, name in enumerate(classes)}}), encoding='utf-8')
        for patcher in (patch.object(predictions, '_join_elo', lambda df, kind: df),
                        patch.object(predictions.mlBridgeAiLib, 'predict_model', self.predict)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def predict(self, folder, name, df, top_k, return_probs):
        """A model that always expects what the column 'expected' says."""
        target = next(t for t in self.classes if name.endswith(f'predicted_{t.lower()}_torch_model'))
        if target == 'Pct_NS':
            return pl.DataFrame({'Pct_NS_Pred': df['expected'] / 10 + 0.3})
        return pl.DataFrame({f'{target}_Probs': [[0.97 if i == e else 0.01 for i in range(4)] for e in df['expected']]})

    def game(self, sections):
        expected = [(3 * row + row // 2) % 4 for row in range(len(sections))]
        return pl.DataFrame({
            'row': range(len(sections)), 'section_id': sections, 'expected': expected, 'Board': [row % 5 + 1 for row in range(len(sections))],
            'PBN': [f'deal {row % 5}' for row in range(len(sections))], 'Pct_NS': [0.5] * len(sections),
            'Contract': [CONTRACTS[e] for e in expected], 'Declarer_Direction': [CONTRACTS[e][-1] for e in expected],
            **{f'Player_ID_{seat}': [f'{seat}{row}' for row in range(len(sections))] for seat in 'NESW'},
            **{f'Player_Name_{seat}': [f'name {seat}{row}' for row in range(len(sections))] for seat in 'NESW'}})

    def test_rows(self):
        for sections in ([22] * 8 + [11] * 8, [11, 22] * 8, [33] * 5 + [22] * 6 + [11] * 5, [11] * 16):
            df = predictions.predict_game_results(self.game(sections), 'club', self.models)
            self.assertEqual(df['Contract_Pred'].to_list(), df['Contract'].to_list(), sections)
            self.assertEqual(df['Declarer_Direction_Pred'].to_list(), df['Declarer_Direction'].to_list())
            self.assertEqual(df['Declarer_ID_Pred'].to_list(), [f'{seat}{row}' for seat, row in df.select('Declarer_Direction', 'row').iter_rows()])
            self.assertEqual(sorted(df['row']), list(range(16)))


if __name__ == '__main__':
    unittest.main()
