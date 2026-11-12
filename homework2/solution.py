"""实验二：A*、Minimax 与 Alpha-Beta"""

import heapq
import math

DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def _neighbors(r, c, rows, cols):
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < rows and 0 <= nc < cols:
            yield nr, nc


def _manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _entry_cost(cell):
    # 进入某格的代价；X 不可走，S/E 不计代价
    if cell == 'X':
        return None
    if cell in ('S', 'E'):
        return 0
    if isinstance(cell, int):
        return cell
    if isinstance(cell, str) and cell.isdigit():
        return int(cell)
    return 1


def _astar(start, end, grid, cost_of, heuristic=_manhattan):
    rows, cols = len(grid), len(grid[0])
    dist = {start: 0}
    parent = {}
    pq = [(heuristic(start, end), 0, start)]

    while pq:
        _, g, cur = heapq.heappop(pq)
        if g > dist.get(cur, math.inf):
            continue
        if cur == end:
            path = [cur]
            while cur != start:
                cur = parent[cur]
                path.append(cur)
            return path[::-1], g
        for nb in _neighbors(cur[0], cur[1], rows, cols):
            step = cost_of(grid[nb[0]][nb[1]])
            if step is None:
                continue
            ng = g + step
            if ng < dist.get(nb, math.inf):
                dist[nb] = ng
                parent[nb] = cur
                heapq.heappush(pq, (ng + heuristic(nb, end), ng, nb))
    return [], -1


# ---------- 题目一：迷宫寻路 ----------

def solve_maze(start, end, grid):
    path, _ = _astar(start, end, grid, lambda ch: None if ch == 'X' else 1)
    return path


# ---------- 题目二：加权地形 ----------

def solve_weighted(start, end, grid):
    _, cost = _astar(start, end, grid, _entry_cost)
    return cost


# ---------- 题目三：Alpha-Beta ----------

class TreeNode:
    def __init__(self, value=None, children=None, is_max=True):
        self.value = value
        self.children = children or []
        self.is_max = is_max


def build_tree(data):
    if 'value' in data:
        return TreeNode(value=data['value'])
    children = [build_tree(c) for c in data.get('children', [])]
    return TreeNode(children=children, is_max=data.get('is_maximizing_player', True))


def alpha_beta(node, alpha=-math.inf, beta=math.inf):
    if not node.children:
        return node.value
    if node.is_max:
        best = -math.inf
        for child in node.children:
            best = max(best, alpha_beta(child, alpha, beta))
            alpha = max(alpha, best)
            if alpha >= beta:
                break
        return best
    best = math.inf
    for child in node.children:
        best = min(best, alpha_beta(child, alpha, beta))
        beta = min(beta, best)
        if beta <= alpha:
            break
    return best


def solve_tree(tree_structure):
    return alpha_beta(build_tree(tree_structure))


# ---------- 题目四：宝藏分配 ----------

TREASURE_GRID = [
    ['A', '1', '1', 'X', '2', '1', 'T1'],
    ['1', 'X', '6', 'X', '1', 'X', '1'],
    ['1', '1', 'T2', '1', '1', '1', '1'],
    ['X', '1', 'X', '8', 'X', '1', 'X'],
    ['1', '1', '1', '1', 'T3', '1', '1'],
    ['1', 'X', '9', 'X', '1', 'X', '1'],
    ['T4', '1', '1', 'X', '1', '1', 'B'],
]

POS = {'A': (0, 0), 'B': (6, 6), 'T1': (0, 6), 'T2': (2, 2), 'T3': (4, 4), 'T4': (6, 0)}
VALUE = {'T1': 9, 'T2': 6, 'T3': 7, 'T4': 7}


def distance_matrix():
    names = ['A', 'B', 'T1', 'T2', 'T3', 'T4']
    mat = {}
    for a in names:
        mat[a] = {}
        for b in names:
            if a == b:
                mat[a][b] = 0
            else:
                _, d = _astar(POS[a], POS[b], TREASURE_GRID, _entry_cost)
                mat[a][b] = d
    return mat


def _play(pos_a, pos_b, left, u, turn, depth, alpha, beta, prune, dist, nodes):
    """turn=0 表示 A(MAX)，turn=1 表示 B(MIN)；u = A分 - B分"""
    nodes[0] += 1
    if depth == 0 or not left:
        return u

    if turn == 0:
        best = -math.inf
        for t in sorted(left):
            gain = VALUE[t] - dist[pos_a][t]
            val = _play(t, pos_b, left - {t}, u + gain, 1,
                        depth - 1, alpha, beta, prune, dist, nodes)
            best = max(best, val)
            if prune:
                alpha = max(alpha, best)
                if alpha >= beta:
                    break
        return best

    best = math.inf
    for t in sorted(left):
        gain = VALUE[t] - dist[pos_b][t]
        val = _play(pos_a, t, left - {t}, u - gain, 0,
                    depth - 1, alpha, beta, prune, dist, nodes)
        best = min(best, val)
        if prune:
            beta = min(beta, best)
            if beta <= alpha:
                break
    return best


def best_move(depth, prune, dist):
    left = set(VALUE)
    nodes = [0]
    best_val, best_t = -math.inf, None
    alpha = -math.inf
    for t in sorted(left):
        gain = VALUE[t] - dist['A'][t]
        val = _play(t, 'B', left - {t}, gain, 1,
                    depth - 1, alpha, math.inf, prune, dist, nodes)
        if val > best_val:
            best_val, best_t = val, t
        alpha = max(alpha, val)
    return best_t, best_val, nodes[0]


def solve_treasure():
    dist = distance_matrix()
    out = {'distance_matrix': dist}
    for h in (2, 4):
        for prune, name in ((False, 'minimax'), (True, 'alphabeta')):
            t, v, n = best_move(h, prune, dist)
            out['H%d_%s' % (h, name)] = {'best_target': t, 'best_value': v, 'nodes': n}
    return out
