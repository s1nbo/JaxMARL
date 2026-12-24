import pytest
from gradelab.check_game import check_game
from gradelab.games.catan import CatanGameAdapter


@pytest.mark.parametrize("points", [4, 10])
def test_game_checks(points):
    out = check_game(CatanGameAdapter(victory_points=points), num_games=16)
    assert out["max_steps"] == 1000
