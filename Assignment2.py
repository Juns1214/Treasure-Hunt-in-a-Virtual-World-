import heapq
import numpy as np
from typing import List
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import math
from enum import Enum


class CellType(Enum):
    empty = 0
    entry = 1
    obstacle = 2
    trap_1 = 3
    trap_2 = 4
    trap_3 = 5
    trap_4 = 6
    reward_1 = 7
    reward_2 = 8
    treasure = 9

#coordinate for each cell
class Position:
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __hash__(self):
        return hash((self.x, self.y))

    def __eq__(self, other):
        return isinstance(other, Position) and self.x == other.x and self.y == other.y


class Cube:
    def __init__(self, q: int, r: int, s: int):
        self.q = q
        self.r = r
        self.s = s


class State:
    def __init__(self, current_position, treasures_found, gravity_effect,
                 speed_effect, energy_consumed, steps_taken,
                 next_step_cost, parent_node = None, triggered_positions=frozenset()):
        self.current_position = current_position
        self.treasures_found = treasures_found
        self.gravity_effect = gravity_effect
        self.speed_effect = speed_effect
        self.energy_consumed = energy_consumed
        self.steps_taken = steps_taken
        self.next_step_cost = next_step_cost
        self.parent_node = parent_node
        self.triggered_positions = triggered_positions


    def __hash__(self):
        return hash((
            self.current_position,
            self.treasures_found,
            round(self.gravity_effect, 2),
            round(self.speed_effect, 2),
        ))

    def __eq__(self, other):
        return (
                isinstance(other, State) and
                self.current_position == other.current_position and
                self.treasures_found == other.treasures_found and
                abs(self.gravity_effect - other.gravity_effect) < 1e-5 and
                abs(self.speed_effect - other.speed_effect) < 1e-5
        )

class AStarSearch:
    def __init__(self, hexagon_grid_map: List[List[int]], start_node: Position):
        self.grid = np.array(hexagon_grid_map)
        self.height, self.width = self.grid.shape
        self.start_node = start_node
        self.treasures = self.find_treasure()

    def find_treasure(self) -> List[Position]:
        return [Position(x, y)
                for y in range(self.height)
                for x in range(self.width)
                if self.grid[y, x] == CellType.treasure.value]

    def get_neighbors(self, current_position: Position) -> List[Position]:
        x, y = current_position.x, current_position.y
        # Hexagon offset coordinates - different patterns for even/odd columns
        odd_offsets = [(+1, 0), (+1, -1), (0, -1), (-1, -1), (-1, 0), (0, +1)]
        even_offsets = [(+1, +1), (+1, 0), (0, -1), (-1, 0), (-1, +1), (0, +1)]
        offsets = even_offsets if x % 2 == 0 else odd_offsets

        neighbors = []
        for direction_x, direction_y in offsets:
            # Get the neighbour node based on 6 possible direction to travel
            new_x, new_y = current_position.x + direction_x, current_position.y + direction_y
            if 0 <= new_x < self.width and 0 <= new_y < self.height:
                if self.grid[new_y, new_x] != CellType.obstacle.value:
                    neighbors.append(Position(new_x, new_y))
        return neighbors

    def handle_cell_event(self, state, current_position):
        current_cell_type = CellType(self.grid[current_position.y, current_position.x])
        collected_treasure = state.treasures_found
        new_position = current_position
        new_gravity = state.gravity_effect
        new_speed = state.speed_effect
        triggered_positions = state.triggered_positions
        min_effect = 0.25
        max_effect = 4.0

        if current_position not in triggered_positions:
            updated_triggered = set(triggered_positions) | {current_position}

            match current_cell_type:
                case CellType.treasure:
                    collected_treasure = state.treasures_found | {current_position}

                case CellType.trap_1:
                    new_gravity = min(new_gravity * 2, max_effect)

                case CellType.trap_2:
                    new_speed = max(new_speed / 2, min_effect)

                case CellType.trap_3:
                    if state.parent_node and state.parent_node.parent_node:
                        two_moves_backward = state.parent_node.parent_node.current_position

                        if 0 <= two_moves_backward.x < self.width and 0 <= two_moves_backward.y < self.height:
                            if self.grid[two_moves_backward.y, two_moves_backward.x] != CellType.obstacle.value:
                                new_position = Position(two_moves_backward.x, two_moves_backward.y)

                case CellType.trap_4:
                    collected_treasure = frozenset()

                case CellType.reward_1:
                    new_gravity = max(new_gravity / 2, min_effect)

                case CellType.reward_2:
                    new_speed = min(new_speed * 2, max_effect)

            triggered_positions = frozenset(updated_triggered)

        return State(new_position, collected_treasure, new_gravity, new_speed,
                     state.energy_consumed, state.steps_taken, state.next_step_cost,
                     state.parent_node, triggered_positions)

    @staticmethod
    def calculate_energy_cost(state: State) -> float:
        energy_cost = state.gravity_effect * (1 / state.speed_effect)
        return energy_cost

    def heuristic_function(self, state):
        # If all treasures are found, nothing to calculate
        if len(state.treasures_found) == len(self.treasures):
            return 0

        uncollected_treasure = [t for t in self.treasures if t not in state.treasures_found]

        if not uncollected_treasure:
            return 0

        nearest_distance = min(self.hexagon_distance(state.current_position, t)
                               for t in uncollected_treasure)
        return nearest_distance

    @staticmethod
    def even_q_to_cube(pos: Position) -> Cube:
        q = pos.x
        r = pos.y - (pos.x + (pos.x & 1)) // 2
        s = -q - r
        return Cube(q, r, s)

    @staticmethod
    def cube_distance(a: Cube, b: Cube) -> float:
        return (abs(a.q - b.q) + abs(a.r - b.r) + abs(a.s - b.s)) / 2

    @staticmethod
    def hexagon_distance(a: Position, b: Position) -> float:
        cube_a = AStarSearch.even_q_to_cube(a)
        cube_b = AStarSearch.even_q_to_cube(b)
        return AStarSearch.cube_distance(cube_a, cube_b)

    def is_goal_reached(self, state):
        all_treasure_collected = len(state.treasures_found) == len(self.treasures)
        return all_treasure_collected

    def search(self):
        initial_state = State(self.start_node, frozenset(), 1.0, 1.0, 0.0, 0, 1.0)
        frontier = [(self.heuristic_function(initial_state), 0, initial_state)]
        g_score = {initial_state: 0}
        solution = {}
        explored_node = set()
        step_counter = 0

        in_game_state = {
            'nodes_explored': 0,
            'max_queue_size': 0,
            'total_energy': 0,
            'total_step': 0
        }

        while frontier:
            in_game_state['max_queue_size'] = max(in_game_state['max_queue_size'], len(frontier))
            _, _, current_node = heapq.heappop(frontier)

            if current_node in explored_node:
                continue

            explored_node.add(current_node)
            in_game_state['nodes_explored'] += 1

            if self.is_goal_reached(current_node):
                solution = [current_node]
                trace_node = current_node

                while trace_node.parent_node is not None:
                    trace_node = trace_node.parent_node
                    solution.insert(0, trace_node)

                in_game_state['total_energy'] = solution[-1].energy_consumed
                in_game_state['total_step'] = solution[-1].steps_taken

                print("Step to collect all the treasure: ")
                for i, state in enumerate(solution):
                    cell_value = self.grid[state.current_position.y][state.current_position.x]
                    cell_type = CellType(cell_value)
                    print(f"Step {i+1}: Position ({state.current_position.x},{state.current_position.y}) | "
                          f"Cell Type: {cell_type.name.replace('_', ' ').title()} | "
                          f"Treasures: {len(state.treasures_found)} | "
                          f"Gravity: {state.gravity_effect:.2f} | Speed: {state.speed_effect:.2f} | "
                          f"Energy: {state.energy_consumed:.2f} | next_step_cost: {state.next_step_cost:.2f}")

                print(f"\nSummary:")
                print(f"Total Energy: {in_game_state['total_energy']:.2f}")
                print(f"Total Steps: {in_game_state['total_step']}")
                print(f"Nodes Explored: {in_game_state['nodes_explored']}")
                print(f"Max Queue Size: {in_game_state['max_queue_size']}")

                return solution, in_game_state

            for neighbor in self.get_neighbors(current_node.current_position):
                next_state = self.handle_cell_event(current_node, neighbor)
                move_cost = self.calculate_energy_cost(current_node)
                total_energy = current_node.energy_consumed + move_cost
                total_steps = current_node.steps_taken + 1
                next_step_cost = next_state.gravity_effect * next_state.speed_effect

                updated_state = State(next_state.current_position, next_state.treasures_found,
                                      next_state.gravity_effect, next_state.speed_effect,
                                      total_energy, total_steps, next_step_cost, current_node, next_state.triggered_positions)

                if updated_state in explored_node:
                    continue

                tentative_g = g_score[current_node] + move_cost
                if updated_state not in g_score or tentative_g < g_score[updated_state]:
                    solution[updated_state] = current_node
                    g_score[updated_state] = tentative_g
                    est_cost = tentative_g + self.heuristic_function(updated_state)
                    step_counter += 1
                    heapq.heappush(frontier, (est_cost, step_counter, updated_state))

        print("No solution found.")
        return None, in_game_state

    def visualize_solution_pathway(self, path: List[State]):
        fig, ax = plt.subplots(figsize=(12, 10))

        cell_color = {
            CellType.empty: 'white',
            CellType.entry: 'lightgray',
            CellType.obstacle: 'black',
            CellType.treasure: 'gold',
        }

        for trap in [CellType.trap_1, CellType.trap_2, CellType.trap_3, CellType.trap_4]:
            cell_color[trap] = 'plum'

        for reward in [CellType.reward_1, CellType.reward_2]:
            cell_color[reward] = 'lightgreen'

        def get_hex_coordinate(col, row):
            x = 3.0 / 2.0 * col
            y = math.sqrt(3) * (row + 0.5 * ((col + 1) % 2))  # Offset even columns instead of odd
            return x, y

        # Hexagon radius, to eliminate gaps
        hex_radius = 0.70

        # r is row
        for r in range(self.height):
            # q is column
            for q in range(self.width):
                cell_type = CellType(self.grid[r, q])
                hex_x, hex_y = get_hex_coordinate(q, r)
                color = cell_color.get(cell_type, 'white')

                # Create hexagon
                hex_cell = patches.RegularPolygon((hex_x, hex_y), numVertices=6, radius=hex_radius,
                                                  facecolor=color, edgecolor='black', linewidth=0.5)
                ax.add_patch(hex_cell)

                cell_labels = {
                    CellType.entry: 'Entry',
                    CellType.treasure: 'Treasure',
                    CellType.trap_1: '⊝, Trap 1',
                    CellType.trap_2: '⊕, Trap 2',
                    CellType.trap_3: '⊗, Trap 3',
                    CellType.trap_4: '⊘, Trap 4',
                    CellType.reward_1: '⊞,Reward1',
                    CellType.reward_2: '⊠,Reward2'
                }

                label = cell_labels.get(cell_type, "")
                if label:
                    ax.text(hex_x, hex_y, label, ha='center', va='center', fontsize=10, fontweight='bold')

        if path:
            path_coords = [get_hex_coordinate(s.current_position.x, s.current_position.y) for s in path]
            path_x, path_y = zip(*path_coords)

            ax.plot(path_x, path_y, 'r-', linewidth=3, alpha=0.7, label='Path')
            ax.plot(path_x[0], path_y[0], 'go', markersize=10, label='Start')
            ax.plot(path_x[-1], path_y[-1], 'ro', markersize=10, label='End')

        max_x = 3.0 / 2.0 * (self.width - 1) + hex_radius
        max_y = math.sqrt(3) * (self.height - 1 + 0.5) + hex_radius

        ax.set_xlim(-hex_radius, max_x + hex_radius)
        ax.set_ylim(-hex_radius, max_y + hex_radius)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set_title('Treasure hunt in a virtual world')
        ax.legend()
        plt.tight_layout()
        plt.show()


def main():
    state_space = [
        [1, 0, 0, 0, 7, 0, 0, 0, 0, 0],
        [0, 4, 0, 6, 9, 0, 5, 0, 2, 0],
        [0, 0, 2, 0, 2, 0, 0, 8, 3, 0],
        [2, 7, 0, 2, 0, 5, 2, 9, 0, 9],
        [0, 0, 4, 9, 2, 0, 2, 2, 0, 0],
        [0, 0, 0, 0, 0, 8, 0, 0, 0, 0],
    ]

    start_node = Position(0, 0)
    a_star_algorithm = AStarSearch(state_space, start_node)
    path, stats = a_star_algorithm.search()
    if path:
        a_star_algorithm.visualize_solution_pathway(path)


if __name__ == "__main__":
    main()