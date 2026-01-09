import numpy as np
import random
import tkinter as tk
from tkinter import ttk, messagebox
import threading
import time


class TreasureHuntGame:
    def __init__(self, size=5):
        self.size = size
        self.reset()

    def reset(self):
        """Reset game ke posisi awal"""
        self.agent_pos = [0, 0]
        self.treasure_pos = [self.size-1, self.size-1]
        self.trap_pos = [[1, 1], [2, 3], [3, 1]]
        self.visited = set()
        self.visited.add(tuple(self.agent_pos))
        return self.get_state()

    def get_state(self):
        """Konversi posisi ke state ID"""
        return self.agent_pos[0] * self.size + self.agent_pos[1]

    def step(self, action):
        """
        Lakukan aksi:
        0: Atas, 1: Bawah, 2: Kiri, 3: Kanan
        """
        old_pos = self.agent_pos.copy()

        if action == 0 and self.agent_pos[0] > 0:  # Atas
            self.agent_pos[0] -= 1
        elif action == 1 and self.agent_pos[0] < self.size-1:  # Bawah
            self.agent_pos[0] += 1
        elif action == 2 and self.agent_pos[1] > 0:  # Kiri
            self.agent_pos[1] -= 1
        elif action == 3 and self.agent_pos[1] < self.size-1:  # Kanan
            self.agent_pos[1] += 1

        # Hitung reward
        reward = -0.1  # Penalty kecil untuk setiap langkah
        done = False

        # Bonus jika mencapai sel baru
        if tuple(self.agent_pos) not in self.visited:
            reward += 0.5
            self.visited.add(tuple(self.agent_pos))

        # Penalty jika kembali ke posisi yang sudah dikunjungi
        if self.agent_pos == old_pos:
            reward -= 1.0  # Penalty besar untuk menabrak dinding

        if self.agent_pos == self.treasure_pos:
            reward = 100  # Reward besar untuk menemukan harta
            done = True
        elif self.agent_pos in self.trap_pos:
            reward = -50  # Penalty besar untuk jebakan
            done = True

        return self.get_state(), reward, done


class QLearningAgent:
    def __init__(self, n_states, n_actions, learning_rate=0.2,
                 discount_factor=0.99, epsilon=1.0, epsilon_decay=0.995):
        self.q_table = np.zeros((n_states, n_actions))
        self.lr = learning_rate
        self.gamma = discount_factor
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = 0.01
        self.n_actions = n_actions

    def choose_action(self, state, greedy=False):
        """Pilih aksi menggunakan epsilon-greedy"""
        if greedy:
            return np.argmax(self.q_table[state])

        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        return np.argmax(self.q_table[state])

    def learn(self, state, action, reward, next_state, done):
        """Update Q-table dengan Q-Learning formula"""
        current_q = self.q_table[state, action]

        if done:
            target_q = reward
        else:
            target_q = reward + self.gamma * np.max(self.q_table[next_state])

        # Q-Learning update rule
        self.q_table[state, action] = current_q + \
            self.lr * (target_q - current_q)

    def decay_epsilon(self):
        """Kurangi epsilon untuk mengurangi eksplorasi"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)


class GameGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("🎮 Treasure Hunt - Q-Learning Game")
        self.root.geometry("800x700")
        self.root.resizable(False, False)
        self.root.configure(bg='#2c3e50')

        self.env = TreasureHuntGame(size=5)
        self.agent = QLearningAgent(n_states=25, n_actions=4)
        self.is_training = False
        self.is_playing = False
        self.visited_positions = []

        self.setup_gui()

    def setup_gui(self):
        # Header
        header_frame = tk.Frame(self.root, bg='#34495e', height=80)
        header_frame.pack(fill='x', padx=10, pady=10)

        title_label = tk.Label(header_frame, text="🎮 TREASURE HUNT",
                               font=('Arial', 24, 'bold'),
                               bg='#34495e', fg='#ecf0f1')
        title_label.pack(pady=5)

        subtitle_label = tk.Label(header_frame, text="Q-Learning Reinforcement Learning Game",
                                  font=('Arial', 12),
                                  bg='#34495e', fg='#bdc3c7')
        subtitle_label.pack()

        # Main container
        main_container = tk.Frame(self.root, bg='#2c3e50')
        main_container.pack(fill='both', expand=True, padx=10, pady=5)

        # Left panel - Game Board
        left_panel = tk.Frame(
            main_container, bg='#34495e', relief='raised', bd=2)
        left_panel.pack(side='left', fill='both', expand=True, padx=5)

        board_label = tk.Label(left_panel, text="GAME BOARD",
                               font=('Arial', 14, 'bold'),
                               bg='#34495e', fg='#ecf0f1')
        board_label.pack(pady=10)

        # Canvas untuk game board
        self.canvas = tk.Canvas(left_panel, width=400, height=400,
                                bg='#ecf0f1', highlightthickness=2,
                                highlightbackground='#95a5a6')
        self.canvas.pack(pady=10, padx=10)

        # Right panel - Controls & Info
        right_panel = tk.Frame(
            main_container, bg='#34495e', relief='raised', bd=2)
        right_panel.pack(side='right', fill='both', padx=5)

        # Info section
        info_label = tk.Label(right_panel, text="STATISTICS",
                              font=('Arial', 14, 'bold'),
                              bg='#34495e', fg='#ecf0f1')
        info_label.pack(pady=10)

        self.info_frame = tk.Frame(
            right_panel, bg='#2c3e50', relief='sunken', bd=2)
        self.info_frame.pack(padx=10, pady=5, fill='x')

        self.episode_label = tk.Label(self.info_frame, text="Episode: 0",
                                      font=('Arial', 11),
                                      bg='#2c3e50', fg='#3498db')
        self.episode_label.pack(pady=5)

        self.reward_label = tk.Label(self.info_frame, text="Avg Reward: 0.00",
                                     font=('Arial', 11),
                                     bg='#2c3e50', fg='#2ecc71')
        self.reward_label.pack(pady=5)

        self.epsilon_label = tk.Label(self.info_frame, text="Epsilon: 1.000",
                                      font=('Arial', 11),
                                      bg='#2c3e50', fg='#e74c3c')
        self.epsilon_label.pack(pady=5)

        self.step_label = tk.Label(self.info_frame, text="Steps: 0",
                                   font=('Arial', 11),
                                   bg='#2c3e50', fg='#f39c12')
        self.step_label.pack(pady=5)

        self.action_label = tk.Label(self.info_frame, text="Action: -",
                                     font=('Arial', 11),
                                     bg='#2c3e50', fg='#9b59b6')
        self.action_label.pack(pady=5)

        # Progress bar
        self.progress = ttk.Progressbar(
            right_panel, mode='determinate', length=250)
        self.progress.pack(pady=10)

        # Buttons
        btn_frame = tk.Frame(right_panel, bg='#34495e')
        btn_frame.pack(pady=20)

        self.train_btn = tk.Button(btn_frame, text="🎓 Train Agent",
                                   command=self.start_training,
                                   font=('Arial', 12, 'bold'),
                                   bg='#3498db', fg='white',
                                   width=15, height=2,
                                   cursor='hand2')
        self.train_btn.pack(pady=5)

        self.play_btn = tk.Button(btn_frame, text="▶️ Play Demo",
                                  command=self.start_demo,
                                  font=('Arial', 12, 'bold'),
                                  bg='#2ecc71', fg='white',
                                  width=15, height=2,
                                  cursor='hand2',
                                  state='disabled')
        self.play_btn.pack(pady=5)

        self.reset_btn = tk.Button(btn_frame, text="🔄 Reset",
                                   command=self.reset_game,
                                   font=('Arial', 12, 'bold'),
                                   bg='#e74c3c', fg='white',
                                   width=15, height=2,
                                   cursor='hand2')
        self.reset_btn.pack(pady=5)

        # Legend
        legend_frame = tk.Frame(
            right_panel, bg='#2c3e50', relief='sunken', bd=2)
        legend_frame.pack(pady=10, padx=10, fill='x')

        tk.Label(legend_frame, text="LEGEND", font=('Arial', 11, 'bold'),
                 bg='#2c3e50', fg='#ecf0f1').pack()
        tk.Label(legend_frame, text="🤖 = Agent", font=('Arial', 10),
                 bg='#2c3e50', fg='#ecf0f1').pack(anchor='w', padx=10)
        tk.Label(legend_frame, text="💎 = Treasure", font=('Arial', 10),
                 bg='#2c3e50', fg='#ecf0f1').pack(anchor='w', padx=10)
        tk.Label(legend_frame, text="🕳️ = Trap", font=('Arial', 10),
                 bg='#2c3e50', fg='#ecf0f1').pack(anchor='w', padx=10)
        tk.Label(legend_frame, text="👣 = Visited", font=('Arial', 10),
                 bg='#2c3e50', fg='#ecf0f1').pack(anchor='w', padx=10)

        # Draw initial board
        self.draw_board()

    def draw_board(self):
        """Gambar game board"""
        self.canvas.delete('all')
        cell_size = 80

        # Draw grid
        for i in range(5):
            for j in range(5):
                x1 = j * cell_size
                y1 = i * cell_size
                x2 = x1 + cell_size
                y2 = y1 + cell_size

                # Warna sel
                color = '#ffffff'

                # Highlight visited cells
                if [i, j] in self.visited_positions and [i, j] != self.env.agent_pos:
                    color = '#d5dbdb'

                if [i, j] == self.env.agent_pos:
                    color = '#3498db'
                elif [i, j] == self.env.treasure_pos:
                    color = '#f1c40f'
                elif [i, j] in self.env.trap_pos:
                    color = '#e74c3c'

                self.canvas.create_rectangle(x1, y1, x2, y2,
                                             fill=color, outline='#7f8c8d', width=2)

                # Draw icons
                cx = x1 + cell_size // 2
                cy = y1 + cell_size // 2

                if [i, j] == self.env.agent_pos:
                    self.canvas.create_text(
                        cx, cy, text='🤖', font=('Arial', 40))
                elif [i, j] == self.env.treasure_pos:
                    self.canvas.create_text(
                        cx, cy, text='💎', font=('Arial', 40))
                elif [i, j] in self.env.trap_pos:
                    self.canvas.create_text(
                        cx, cy, text='🕳️', font=('Arial', 40))
                elif [i, j] in self.visited_positions:
                    self.canvas.create_text(
                        cx, cy, text='👣', font=('Arial', 20))

    def start_training(self):
        """Mulai training agent"""
        if self.is_training or self.is_playing:
            return

        self.is_training = True
        self.train_btn.config(state='disabled')
        self.play_btn.config(state='disabled')
        self.reset_btn.config(state='disabled')

        thread = threading.Thread(target=self.train_agent)
        thread.daemon = True
        thread.start()

    def train_agent(self):
        """Training agent dengan Q-Learning"""
        episodes = 1000  # Increased episodes
        rewards_history = []

        for episode in range(episodes):
            state = self.env.reset()
            total_reward = 0
            steps = 0
            done = False

            while not done and steps < 100:
                action = self.agent.choose_action(state)
                next_state, reward, done = self.env.step(action)
                self.agent.learn(state, action, reward, next_state, done)

                state = next_state
                total_reward += reward
                steps += 1

            self.agent.decay_epsilon()
            rewards_history.append(total_reward)

            # Update GUI
            if (episode + 1) % 10 == 0:
                avg_reward = np.mean(
                    rewards_history[-50:]) if len(rewards_history) >= 50 else np.mean(rewards_history)
                self.root.after(0, self.update_training_info, episode+1,
                                avg_reward, self.agent.epsilon, episodes)

        self.is_training = False
        self.root.after(0, self.training_complete)

    def update_training_info(self, episode, avg_reward, epsilon, total_episodes):
        """Update info training"""
        self.episode_label.config(text=f"Episode: {episode}/{total_episodes}")
        self.reward_label.config(text=f"Avg Reward: {avg_reward:.2f}")
        self.epsilon_label.config(text=f"Epsilon: {epsilon:.3f}")
        self.progress['value'] = (episode / total_episodes) * 100

    def training_complete(self):
        """Training selesai"""
        self.train_btn.config(state='normal')
        self.play_btn.config(state='normal')
        self.reset_btn.config(state='normal')
        messagebox.showinfo("Training Complete",
                            "Agent berhasil dilatih!\nKlik 'Play Demo' untuk melihat hasilnya.")

    def start_demo(self):
        """Mulai demo agent"""
        if self.is_training or self.is_playing:
            return

        self.is_playing = True
        self.train_btn.config(state='disabled')
        self.play_btn.config(state='disabled')
        self.reset_btn.config(state='disabled')

        thread = threading.Thread(target=self.play_demo)
        thread.daemon = True
        thread.start()

    def play_demo(self):
        """Demo agent bermain"""
        state = self.env.reset()
        self.visited_positions = []
        done = False
        steps = 0
        total_reward = 0
        actions_name = ['⬆️ UP', '⬇️ DOWN', '⬅️ LEFT', '➡️ RIGHT']

        self.root.after(0, self.draw_board)
        time.sleep(1)

        while not done and steps < 50:
            # Use greedy policy (no exploration)
            action = self.agent.choose_action(state, greedy=True)
            next_state, reward, done = self.env.step(action)
            total_reward += reward
            steps += 1

            self.visited_positions.append(self.env.agent_pos.copy())

            self.root.after(0, self.update_demo_info, steps,
                            total_reward, actions_name[action])
            self.root.after(0, self.draw_board)

            state = next_state
            time.sleep(0.5)

        result = "MENANG! 🎉" if reward > 0 else "KALAH! 💥"
        self.root.after(0, lambda: messagebox.showinfo("Game Over",
                                                       f"{result}\nTotal Steps: {steps}\nTotal Reward: {total_reward:.2f}"))

        self.is_playing = False
        self.root.after(0, self.demo_complete)

    def update_demo_info(self, steps, total_reward, action):
        """Update info demo"""
        self.step_label.config(text=f"Steps: {steps}")
        self.reward_label.config(text=f"Total Reward: {total_reward:.2f}")
        self.action_label.config(text=f"Action: {action}")

    def demo_complete(self):
        """Demo selesai"""
        self.train_btn.config(state='normal')
        self.play_btn.config(state='normal')
        self.reset_btn.config(state='normal')
        self.visited_positions = []

    def reset_game(self):
        """Reset game dan agent"""
        self.env.reset()
        self.agent = QLearningAgent(n_states=25, n_actions=4)
        self.visited_positions = []
        self.episode_label.config(text="Episode: 0")
        self.reward_label.config(text="Avg Reward: 0.00")
        self.epsilon_label.config(text="Epsilon: 1.000")
        self.step_label.config(text="Steps: 0")
        self.action_label.config(text="Action: -")
        self.progress['value'] = 0
        self.play_btn.config(state='disabled')
        self.draw_board()


if __name__ == "__main__":
    root = tk.Tk()
    app = GameGUI(root)
    root.mainloop()
