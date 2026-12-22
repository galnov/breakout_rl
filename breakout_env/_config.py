"""The game's constants (the environment's internals). The same numbers are in _web/game.js."""

# ---------------------------------------------------------------- the screen and the bricks
SCREEN = 48                # the network sees 48 x 48 pixels
BRICK_ROWS = 5
BRICK_COLS = 8
BRICK_W = 6                # a brick's cell (it is drawn 1 pixel narrower, so there is a gap)
BRICK_H = 3                # (drawn 2 pixels tall)
BRICK_TOP = 6              # the first row starts at y = 6
PADDLE_W = 8
PADDLE_Y = 44              # the paddle's top edge (it is 2 pixels tall)

# ---------------------------------------------------------------- motion
DT = 1 / 15                # one decision every 1/15 s
SUBSTEPS = 4               # physics steps per decision (a ball can't jump over a 2-pixel brick)
PADDLE_SPEED = 66.0        # pixels per second - the same for you and the AI
BALL_SPEED = 34.0          # pixels per second at the start of a ball
BALL_SPEED_MAX = 50.0
SPEEDUP = 1.02             # the ball gets 2% faster with every brick
MAX_ANGLE = 60             # degrees from vertical when the ball hits the edge of the paddle
MIN_VY = 0.3               # the ball always moves at least this much vertically (as a share of its speed)

# ---------------------------------------------------------------- a game
LIVES = 3
SERVE_ANGLE = (15, 45)     # a new ball leaves the paddle at a random angle in this range (degrees, left or right)
MAX_STEPS = 3000           # a game ends after 200 s (3000 decisions) no matter what

# ---------------------------------------------------------------- the network's input and output
FRAMES = 2                 # it sees the last 2 screens: one screen shows where things are, two show where they move
ACTIONS = ["stay", "left", "right"]

# ---------------------------------------------------------------- rewards
BRICK_REWARD = 1.0
MISS_REWARD = -1.0
