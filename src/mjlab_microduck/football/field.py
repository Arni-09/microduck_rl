"""Football field geometry, shared by the abstract trainer and the MuJoCo match.

World frame: x along the field, team 0 (blue) defends -x and attacks +x,
team 1 (red) defends +x and attacks -x. The field is closed by low boards
(futsal-with-walls): the ball never leaves play except into a goal, which keeps
the game continuous and removes throw-ins/corners a 25 cm robot can't execute.

Sizes are scaled to a ~25 cm robot that walks at ~0.3 m/s (RoboCup KidSize is
9 x 6 m for 40-90 cm robots; this is roughly that pitch at microduck scale).
"""

FIELD_L = 3.0          # m, goal line to goal line (x in [-L/2, L/2])
FIELD_W = 2.0          # m, board to board (y in [-W/2, W/2])
GOAL_W = 0.6           # m, goal mouth width (y in [-GOAL_W/2, GOAL_W/2])
GOAL_DEPTH = 0.15      # m, goal box depth behind the goal line
WALL_H = 0.20          # m, board height: 8 cm boards were stepped over and straddled
WALL_T = 0.04          # m, board thickness
BALL_R = 0.035         # m, the 70 mm / 15 g floorball of the BallKick task
BALL_MASS = 0.015      # kg

N_PER_TEAM = 3
HL_DT = 0.2            # s, high-level (football) policy period: 5 Hz (10 Hz learned
                       # slower: twice the horizon, and velstand wants persistent commands)
LL_PER_HL = 10         # 50 Hz low-level (velstand) steps per high-level step

# Discrete motion primitives: the football policy picks one body-frame twist
# command (vx, vy, wz) for velstand every HL_DT. velstand has a wide deadband
# (|vx| <= 0.2 or |wz| <= 0.75 alone -> it stands still) and walks at about half
# the commanded speed, so the set holds only commands measured to move the robot
# (scripts/football/game/calibrate.py twist; measured response in the comments).
ACTIONS = (
    (0.0, 0.0, 0.0),     # 0 stand
    (0.40, 0.0, 0.0),    # 1 forward            -> 0.19 m/s
    (0.30, 0.0, 0.0),    # 2 forward slow       -> 0.15 m/s
    (0.40, 0.0, 0.8),    # 3 forward + left     -> 0.19 m/s, +0.43 rad/s
    (0.40, 0.0, -0.8),   # 4 forward + right    -> 0.19 m/s, -0.38 rad/s
    (0.30, 0.0, 0.4),    # 5 forward + slight left  -> 0.14 m/s, +0.17 rad/s
    (0.30, 0.0, -0.4),   # 6 forward + slight right -> 0.15 m/s, -0.17 rad/s
    (0.0, 0.0, 1.0),     # 7 turn left in place  -> ~+0.5 rad/s (bursty)
    (0.0, 0.0, -1.0),    # 8 turn right in place -> ~-0.4 rad/s (bursty)
    (-0.40, 0.0, 0.0),   # 9 backward           -> -0.16 m/s
    (0.0, 0.3, 0.0),     # 10 sidestep left     -> weak, ~0.06 m/s
    (0.0, -0.3, 0.0),    # 11 sidestep right
)
N_ACTIONS = len(ACTIONS)

# Kickoff formation for team 0 in its own half (x<0); team 1 mirrors it.
# (x, y, yaw): a striker near the centre, two players behind.
KICKOFF_FORMATION = (
    (-0.25, 0.00, 0.0),
    (-0.75, 0.45, 0.0),
    (-0.75, -0.45, 0.0),
)


def goal_scored(ball_x: float, ball_y: float) -> int:
    """+1 if team 0 scored (ball fully over the +x goal line inside the mouth),
    -1 if team 1 scored, 0 otherwise."""
    if abs(ball_y) < GOAL_W / 2:
        if ball_x > FIELD_L / 2 + BALL_R:
            return 1
        if ball_x < -FIELD_L / 2 - BALL_R:
            return -1
    return 0
