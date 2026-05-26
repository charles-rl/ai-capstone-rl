import gymnasium as gym
import numpy as np
import wandb
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

# Import your custom environment
from environment import SinglePendulumEnv

# --- HYPERPARAMETERS & RANGES ---
TOTAL_TIMESTEPS = 100_000  # SAC learns very quickly; 50k-100k is usually enough for pendulums

# Specific ranges for the robust training phase
DR_RANGES = {
    "damping": [0.8, 1.2],
    "friction": [0.0, 1.0],
    "armature": [0.0, 0.3]
}

# Extreme ranges for OOD Evaluation testing (to prove robustness)
TEST_CASES = {
    "Default": None,
    "High Friction": {"parameters": [1.0, 4.0, 0.1]}, # Max friction from old MINMAX
    "High Damping": {"parameters": [10.0, 0.5, 0.1]},  # Max damping from old MINMAX
    "High Armature": {"parameters": [1.0, 0.5, 2.0]}  # Max armature from old MINMAX
}

# ==========================================
# 1. GYM WRAPPER FOR DOMAIN RANDOMIZATION
# ==========================================
class DomainRandomizationWrapper(gym.Wrapper):
    def __init__(self, env, dr_ranges):
        super().__init__(env)
        self.dr_ranges = dr_ranges

    def reset(self, *, seed=None, options=None):
        if options is None:
            options = {}
        
        # Sample new physical parameters from the Uniform distribution
        damping = np.random.uniform(*self.dr_ranges["damping"])
        friction = np.random.uniform(*self.dr_ranges["friction"])
        armature = np.random.uniform(*self.dr_ranges["armature"])
        
        # Inject into the options dictionary exactly as your env expects
        options["parameters"] = [damping, friction, armature]
        
        return self.env.reset(seed=seed, options=options)

# ==========================================
# 2. ENVIRONMENT CREATION HELPERS
# ==========================================
def make_env(is_robust=False):
    def _init():
        env = SinglePendulumEnv(render_mode=None)
        if is_robust:
            env = DomainRandomizationWrapper(env, DR_RANGES)
        # Monitor is required by SB3 to log episode returns properly
        return Monitor(env)
    return _init

# ==========================================
# 3. TRAINING FUNCTION
# ==========================================
def train_model(agent_name, is_robust):
    print(f"\n--- Starting Training for {agent_name} ---")
    
    # Initialize wandb (syncs automatically with SB3's tensorboard logger)
    run = wandb.init(
        project="NYCU-AI-Capstone-Project3",
        name=agent_name,
        sync_tensorboard=True,
        config={"is_robust": is_robust, "algorithm": "SAC"}
    )
    
    # Create vectorized environment
    env = DummyVecEnv([make_env(is_robust=is_robust)])
    
    # Initialize SAC (MlpPolicy is standard for state-vector observations)
    model = SAC(
        "MlpPolicy", 
        env,
        verbose=1, 
        tensorboard_log=f"runs/{agent_name}"
    )
    
    # Train
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=True)
    
    # Save the model weights
    model.save(f"models/{agent_name}")
    print(f"Saved {agent_name} to models/{agent_name}.zip")
    
    run.finish()
    env.close()

# ==========================================
# 4. EVALUATION FUNCTION (SIM-TO-REAL TEST)
# ==========================================
def evaluate_robustness():
    print("\n--- Running Sim-to-Real Generalization Evaluation ---")
    baseline_model = SAC.load("models/Baseline_Agent")
    robust_model = SAC.load("models/Robust_Agent")
    
    # Raw environment for testing (no wrapper, we pass options manually)
    test_env = Monitor(SinglePendulumEnv(render_mode=None))
    test_env = DummyVecEnv([lambda: test_env])

    results = {}

    for condition_name, options in TEST_CASES.items():
        print(f"\nEvaluating under condition: {condition_name}")
        
        def run_eval(model):
            # SB3's evaluate_policy does not natively accept reset kwargs mid-loop,
            # so we manually run 10 episodes
            ep_rewards = []
            for _ in range(10):
                # Apply the specific physical parameters for this test case
                obs = test_env.envs[0].reset(options=options)[0]
                done = False
                ep_ret = 0.0
                while not done:
                    action, _ = model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = test_env.envs[0].step(action)
                    done = terminated or truncated
                    ep_ret += reward
                ep_rewards.append(ep_ret)
            return np.mean(ep_rewards), np.std(ep_rewards)

        # Test both models on the current physical condition
        base_mean, base_std = run_eval(baseline_model)
        rob_mean, rob_std = run_eval(robust_model)
        
        results[condition_name] = {
            "Baseline": f"{base_mean:.2f} ± {base_std:.2f}",
            "Robust": f"{rob_mean:.2f} ± {rob_std:.2f}"
        }
        print(f"  Baseline Agent -> {results[condition_name]['Baseline']}")
        print(f"  Robust Agent   -> {results[condition_name]['Robust']}")

    return results

if __name__ == "__main__":
    # 1. Train the standard agent (Default physics)
    # train_model("Baseline_Agent", is_robust=False)
    
    # 2. Train the randomized agent (DR physics)
    # train_model("Robust_Agent", is_robust=True)
    
    # # 3. Evaluate and compare them across different physical extremes
    evaluate_robustness()