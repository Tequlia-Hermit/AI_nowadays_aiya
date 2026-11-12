from solution import solve_maze, solve_weighted, solve_tree, solve_treasure, distance_matrix, best_move


def test_maze():
    grid = [
        ['S', '.', '.', 'X', '.'],
        ['.', 'X', '.', '.', '.'],
        ['.', 'X', '.', 'X', '.'],
        ['.', '.', '.', 'X', 'E'],
        ['X', 'X', '.', '.', '.'],
    ]
    path = solve_maze((0, 0), (3, 4), grid)
    assert path[0] == (0, 0) and path[-1] == (3, 4)
    assert len(path) == 8
    for a, b in zip(path, path[1:]):
        assert abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1
    assert all(grid[r][c] != 'X' for r, c in path)
    assert solve_maze((0, 0), (1, 1), [['S', 'X'], ['X', 'E']]) == []
    print('题目一:', path)


def test_weighted():
    grid = [
        ['S', 1, 1, 8, 1],
        [1, 8, 3, 1, 1],
        [1, 8, 1, 8, 1],
        [1, 1, 1, 8, 1],
        [8, 8, 1, 1, 'E'],
    ]
    cost = solve_weighted((0, 0), (4, 4), grid)
    assert cost == 7, cost
    assert solve_weighted((0, 0), (0, 3), [['S', 'X', 'X', 'E']]) == -1
    print('题目二: 最小代价 =', cost)


def test_tree():
    tree = {
        'is_maximizing_player': True,
        'children': [
            {
                'is_maximizing_player': False,
                'children': [
                    {'is_maximizing_player': True,
                     'children': [{'value': 3}, {'value': 5}]},
                    {'is_maximizing_player': True,
                     'children': [{'value': 6}, {'value': 9}]},
                ],
            },
            {
                'is_maximizing_player': False,
                'children': [
                    {'is_maximizing_player': True,
                     'children': [{'value': 6}, {'value': 9}]},
                    {'is_maximizing_player': True,
                     'children': [{'value': 1}, {'value': 2}]},
                ],
            },
        ],
    }
    assert solve_tree(tree) == 5
    print('题目三: 最佳得分 =', solve_tree(tree))


def test_treasure():
    res = solve_treasure()
    names = ['A', 'B', 'T1', 'T2', 'T3', 'T4']
    print('题目四: 距离矩阵')
    print('      ' + ''.join('%6s' % n for n in names))
    for a in names:
        print('%5s ' % a + ''.join('%6d' % res['distance_matrix'][a][b] for b in names))

    for h in (2, 4):
        mini = res['H%d_minimax' % h]
        ab = res['H%d_alphabeta' % h]
        assert mini['best_target'] == ab['best_target']
        assert mini['best_value'] == ab['best_value']
        print('H=%d  minimax: %s %d (%d 节点)   alpha-beta: %s %d (%d 节点)' % (
            h, mini['best_target'], mini['best_value'], mini['nodes'],
            ab['best_target'], ab['best_value'], ab['nodes']))

    assert res['H2_alphabeta']['best_target'] == 'T2'
    assert res['H2_alphabeta']['best_value'] == -1
    assert res['H4_alphabeta']['best_target'] == 'T3'
    assert res['H4_alphabeta']['best_value'] == 3


if __name__ == '__main__':
    test_maze()
    test_weighted()
    test_tree()
    test_treasure()
    print('全部测试通过')
