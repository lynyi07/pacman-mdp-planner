# mdpAgents.py
# Lyn Yi/28-NOV-2024


from pacman import Directions
from game import Agent
import api
import random
import game
import util

# Constants for game configuration and rewards
CONVERGENCE_THRESHOLD = 0.001
PROBABILITY_INTENDED = 0.8  
PROBABILITY_SIDE = 0.1  

# Constants for small board configurations
SMALL_DISCOUNT_FACTOR = 0.9
SMALL_DEFAULT_REWARD = -0.5
SMALL_FOOD_REWARD = 10
SMALL_FOOD_PROXIMITY_REWARD = 10
SMALL_DANGER_DISTANCE = 2
SMALL_GHOST_PENALTY = -6000
SMALL_TRAP_AREA_PENALTY = -55   
SAFE_TRAP_REWARD = 100
TRAP_STAY_PENALTY= -10

# Constants for large board configurations
LARGE_DISCOUNT_FACTOR = 0.75
LARGE_DEFAULT_REWARD = -1
LARGE_FOOD_REWARD = 20
LARGE_FOOD_PROXIMITY_REWARD = 12
LARGE_DANGER_DISTANCE = 3
LARGE_GHOST_PENALTY = -600
LARGE_GHOST_PROXIMITY_PENALTY = -200
CAPSULE_REWARD = 300
CAPSULE_PROXIMITY_REWARD = 60
LARGE_TRAP_AREA_PENALTY = -100
GHOST_PENALTY_DECAY = 0.8
PROXIMITY_DECAY_FACTOR = 2
EDIBLE_GHOST_REWARD = 300
EDIBLE_REWARD_DISTANCE_DECAY=2
SCARE_TIME_MULTIPLIER= 2

class MDPAgent(Agent):
    def __init__(self):
        """
        Initialize the agent's state.
        """
        self.grid_positions = set() # Valid positions (non-wall)
        self.rewards = {} # Rewards for each valid position on the grid
        self.utilities = {} # Utilities of each valid position (computed by value iteration)
        self.state_transitions_map = {} # State transitions for each position
        self.walls = set()
        self.is_small_board = False
        self.trap_area = [] # High-risk positions where Pacman can get trapped

    def registerInitialState(self, state):
        """
        Set up the initial state by determining grid dimensions, valid positions,
        and initializing rewards and utilities.
        """
        self.walls = set(api.walls(state))
        corners = api.corners(state)

        # Grid dimensions
        width = max(corner[0] for corner in corners) + 1
        height = max(corner[1] for corner in corners) + 1
        self.grid_positions = {(x, y) for x in range(width) for y in range(height) if (x, y) not in self.walls}

        self.is_small_board = self.isSmallBoard(width, height)
        self.trap_area = self.getTrapArea(width, height)

        # Initialize utilities for each position
        default_reward = SMALL_DEFAULT_REWARD if self.is_small_board else LARGE_DEFAULT_REWARD
        for pos in self.grid_positions:
            self.utilities[pos] = default_reward

        # Create state transition mappings
        self.mapTransitions()
        
    def mapTransitions(self):
        """
        Create transition mappings for all valid positions, considering possible movements.
        """
        directions = {
            'North': (0, 1),
            'South': (0, -1),
            'East': (1, 0),
            'West': (-1, 0)
        }
        for position in self.grid_positions:
            state_transitions = {}
            for direction, (dx, dy) in directions.items():
                new_position = (position[0] + dx, position[1] + dy)
                # If the new position is invalid, stay in the current position
                state_transitions[direction] = new_position if new_position in self.grid_positions else position
            self.state_transitions_map[position] = state_transitions

    def getTrapArea(self, width, height):
        """
        Define the trap area on the board.
        - Small boards: A single cell at the center.
        - Large boards: A small central region around the midpoint.
        """
        if self.is_small_board:
            center_x = width // 2
            center_y = height // 2
            return [(center_x, center_y)]
        else:
            center_y = height // 2
            start_x = (width // 2) - 2  
            end_x = (width // 2) + 2
            return [(x, center_y) for x in range(start_x, end_x)]

    def updateRewards(self, state):
        """
        Update the reward values for all positions based on the current game state.
        Differentiates between small and large boards.
        """
        if self.is_small_board:
            self.updateRewardsSmallBoard(state)
        else:
            self.updateRewardsLargeBoard(state)

    def updateRewardsSmallBoard(self, state):
        """
        Update rewards for a small board.
        Includes food rewards, ghost penalties, and trap area considerations.
        """
        for pos in self.grid_positions:
            self.rewards[pos] = SMALL_DEFAULT_REWARD
        pacman_pos = api.whereAmI(state)

        # Food rewards
        for food in api.food(state):
            distance_to_food = util.manhattanDistance(pacman_pos, food)
            proximity_reward = SMALL_FOOD_REWARD + (SMALL_FOOD_PROXIMITY_REWARD / max(1, distance_to_food))
            self.rewards[food] += proximity_reward

        # Ghost penalties
        for ghost_position, scare_time in api.ghostStates(state):
            if scare_time == 0: # Active (non-edible) ghost
                self.rewards[ghost_position] += SMALL_GHOST_PENALTY
                for dx in range(-SMALL_DANGER_DISTANCE, SMALL_DANGER_DISTANCE+1):
                    for dy in range(-SMALL_DANGER_DISTANCE, SMALL_DANGER_DISTANCE+1):
                        danger_zone = (ghost_position[0] + dx, ghost_position[1] + dy)
                        if danger_zone in self.grid_positions:
                            distance_to_ghost = abs(dx) + abs(dy)
                            distance_to_pacman = util.manhattanDistance(danger_zone, pacman_pos)
                            dynamic_penalty = SMALL_GHOST_PENALTY / max(1, distance_to_ghost)
                            adjusted_penalty = dynamic_penalty + (SMALL_GHOST_PENALTY / max(1, distance_to_pacman))
                            self.rewards[danger_zone] += max(self.rewards.get(danger_zone, SMALL_DEFAULT_REWARD), adjusted_penalty)
        
        # Trap area rewards/penalties
        trap_position = self.trap_area[0]  
        distance_to_trap = util.manhattanDistance(pacman_pos, trap_position)
        if self.isTerminalState(state, trap_position):
            # Case 1: Terminal state - Only food left is at the trap area, we don't care about the ghost
            self.rewards[trap_position] += SAFE_TRAP_REWARD
        elif not self.isTerminalState(state, trap_position):
            # Case 2: Not a terminal state - there are other foods remaining
            if self.isSafeToMoveToTrap(state, trap_position, pacman_pos):
                scaled_reward = SAFE_TRAP_REWARD + (10 / max(1, distance_to_trap))  # Scale reward based on proximity
                self.rewards[trap_position] += scaled_reward
            else:
                # Case 3: Ghosts are not at a safe distance, Pacman should avoid the trap area
                self.rewards[trap_position] += SMALL_TRAP_AREA_PENALTY
        else:
            if pacman_pos == trap_position:
                self.rewards[trap_position] += TRAP_STAY_PENALTY 

    def updateRewardsLargeBoard(self, state):
        """
        Update rewards for a large board.
        Includes food, capsule rewards, and ghost penalties.
        """
        for pos in self.grid_positions:
            self.rewards[pos] = LARGE_DEFAULT_REWARD
        pacman_pos = api.whereAmI(state)

        # Food rewards
        for food in api.food(state):
            distance_to_food = util.manhattanDistance(pacman_pos, food)
            dynamic_food_reward = LARGE_FOOD_REWARD + (LARGE_FOOD_PROXIMITY_REWARD / (1 + distance_to_food))
            self.rewards[food] += dynamic_food_reward

        # Capsule rewards
        for capsule in api.capsules(state):
            distance_to_capsule = util.manhattanDistance(pacman_pos, capsule)
            dynamic_capsule_reward = CAPSULE_REWARD + (CAPSULE_PROXIMITY_REWARD  / (1 + distance_to_capsule))
            self.rewards[capsule] += dynamic_capsule_reward

        # Ghost penalties
        for ghost_position, scare_time in api.ghostStatesWithTimes(state):
            ghost_position = (int(ghost_position[0]), int(ghost_position[1]))
            distance_to_pacman = util.manhattanDistance(pacman_pos, ghost_position)
            if scare_time > 0: # Edible ghost
                edible_reward = (EDIBLE_GHOST_REWARD + scare_time * SCARE_TIME_MULTIPLIER) / max(1, distance_to_pacman)
                self.rewards[ghost_position] += edible_reward
            else :  # Active ghost
                distance_to_pacman = util.manhattanDistance(pacman_pos, ghost_position)
                # ghost_penalty = LARGE_GHOST_PENALTY / max(1, distance_to_pacman)
                ghost_penalty = LARGE_GHOST_PENALTY * (GHOST_PENALTY_DECAY ** -distance_to_pacman)
                self.rewards[ghost_position] += ghost_penalty
                
                # Danger zones around active ghosts
                for dx in range(-LARGE_DANGER_DISTANCE, LARGE_DANGER_DISTANCE+1):
                    for dy in range(-LARGE_DANGER_DISTANCE, LARGE_DANGER_DISTANCE+1):
                        danger_zone = (ghost_position[0] + dx, ghost_position[1] + dy)
                        if danger_zone in self.grid_positions:
                            zone_distance = util.manhattanDistance(pacman_pos, danger_zone)
                            #proximity_penalty = LARGE_GHOST_PROXIMITY_PENALTY / max(1, zone_distance)
                            proximity_penalty = LARGE_GHOST_PROXIMITY_PENALTY / (1 + zone_distance ** PROXIMITY_DECAY_FACTOR)
                            self.rewards[danger_zone] += proximity_penalty
        
        # Trap area penalties
        for trap in self.trap_area:
            self.rewards[trap] += LARGE_TRAP_AREA_PENALTY

    def isTerminalState(self, state, trap_area):
        """
        Check if the state is terminal (only food remaining is in the trap area).
        """
        return len(api.food(state)) == 1 and trap_area in api.food(state)

    def isSafeToMoveToTrap(self, state, trap_area, pacman_pos):
        """
        Check if it's safe for Pacman to move to the trap area.
        Safe if all ghosts are far enough and positioned on the left side of the board.
        """
        ghost_positions = [ghost_position[0] for ghost_position in api.ghostStates(state) if ghost_position[1] == 0]
        all_ghosts_on_left = all(ghost_pos[0] < 3 for ghost_pos in ghost_positions)
        ghosts_far_from_pacman = all(util.manhattanDistance(ghost_pos, pacman_pos) > SMALL_DANGER_DISTANCE for ghost_pos in ghost_positions)
        return all_ghosts_on_left and ghosts_far_from_pacman

    def isSmallBoard(self, width, height):
        """
        Determine if the current board is classified as small based on dimensions.
        """
        return width < 9 and height < 9
        
    def valueIteration(self):
        """
        Perform value iteration to calculate utilities for all positions until convergence.
        """
        discount_factor = SMALL_DISCOUNT_FACTOR if self.is_small_board else LARGE_DISCOUNT_FACTOR
        max_change = float('inf')

        while max_change > CONVERGENCE_THRESHOLD:
            max_change = 0
            new_utilities = {}

            for position in self.grid_positions:
                max_utility = float('-inf')
                for action, next_state in self.state_transitions_map[position].items():
                    reward = self.rewards[position]
                    intended_state = next_state
                    side_states = self.getSideStates(position, action)
                    future_utility = (
                        PROBABILITY_INTENDED * self.utilities.get(intended_state, 0) +  
                        PROBABILITY_SIDE * self.utilities.get(side_states[0], 0) + 
                        PROBABILITY_SIDE * self.utilities.get(side_states[1], 0)
                    )
                    value = reward + discount_factor * future_utility
                    max_utility = max(max_utility, value)
                new_utilities[position] = max_utility
                max_change = max(max_change, abs(new_utilities[position] - self.utilities.get(position, 0)))

            self.utilities.update(new_utilities)

    def getSideStates(self, position, action):
        """
        Determine the two possible side states given a position and intended action.
        Side states represent unintended movements due to non-deterministic actions.
        If a side position is invalid (e.g., a wall), it defaults to the current position.
        """
        directions = {
            'North': (0, 1),
            'South': (0, -1),
            'East': (1, 0),
            'West': (-1, 0)
        }

        side_directions = {
            'North': ['East', 'West'],
            'South': ['East', 'West'],
            'East': ['North', 'South'],
            'West': ['North', 'South']
        }

        side_states = []
        for side_direction in side_directions[action]:
            dx, dy = directions[side_direction]
            side_position = (position[0] + dx, position[1] + dy)
            # If the side position is invalid, stay in the current position
            if side_position in self.grid_positions:
                side_states.append(side_position)
            else:
                side_states.append(position)  
        return side_states

    def getAction(self, state):
        """
        Determine Pacman's next action based on utility values of neighboring positions.
        - Updates rewards and utilities using value iteration.
        - Selects the action leading to the position with the highest utility.
        - Resolves ties randomly to introduce variability in behavior.
        - Defaults to 'STOP' if no valid moves are available.
        """
        self.updateRewards(state) # Update rewards based on the current game state
        self.valueIteration() # Recompute utilities

        pacman_pos = api.whereAmI(state)
        best_actions = [] # Store actions with the highest utility
        best_utility = float('-inf')

        # Evaluate each possible action 
        for action, next_pos in self.state_transitions_map.get(pacman_pos, {}).items():
            utility = self.utilities.get(next_pos, -float('inf'))
            if utility > best_utility:
                best_utility = utility
                best_actions = [action]
            elif utility == best_utility:
                best_actions.append(action)
        
        # Choose randomly among the best actions or default to 'STOP'
        best_action = random.choice(best_actions) if best_actions else Directions.STOP

        return api.makeMove(best_action, api.legalActions(state))
