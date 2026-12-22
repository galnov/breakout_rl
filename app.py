"""
The project's web page (Streamlit).

    streamlit run app.py          on your laptop
    Streamlit Community Cloud     the same file, online

The game itself is breakout_env.show_game: you only choose which trained networks (.onnx files) it shows.
Everything else on the page is ordinary Streamlit: change the texts as you like.
"""
from pathlib import Path

import streamlit as st

from breakout_env import show_game

MODELS = Path(__file__).parent / "models"

st.set_page_config(page_title="Pixel Breakout AI", page_icon="🧱", layout="wide")

st.title("Pixel Breakout AI")
st.write("A convolutional network that learned Breakout from nothing but the screen's pixels and the score, "
         "trained with PPO (reinforcement learning).")

# the networks to show, strongest first: {name on the page: .onnx file}
agents = {
    "Fully trained": MODELS / "agent.onnx",
    "After 3M moves": MODELS / "agent_03006464.onnx",
    "After 1M moves": MODELS / "agent_01007616.onnx",
    "After 0.2M moves": MODELS / "agent_00204800.onnx",
}
show_game({name: path for name, path in agents.items() if path.exists()})

with st.expander("How it learned"):
    st.markdown("""
The network gets two gray screens of 48 × 48 pixels (the one before and the one now) and chooses one of three
moves: left, stay or right. Nobody told it what a ball or a paddle is. It only gets **+1** for a brick and
**−1** for a lost ball.

* **The network:** two convolutional layers find shapes on the screen; comparing the two screens shows which
  way the ball moves. A dense layer then gives a score to each move (the policy) and an estimate of the
  points to come (the value).
* **The training:** PPO, with 64 games played at once, for 10 million decisions.
* **The learning stages:** pick an earlier network above to see how it played before it understood the game.
""")
    curves = MODELS / "training_curves.png"
    if curves.exists():
        st.image(str(curves), caption="Bricks per game during training")
