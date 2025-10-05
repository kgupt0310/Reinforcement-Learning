import random
import numpy as np
from matplotlib import pyplot as plt

alpha = 0.01
gamma = 0.9

R = np.full((3,4),-0.04)
R[2,3] = 1
R[1,3] = -1
Qtable = np.zeros((3,4,4),dtype=float)
Q_maxVal = np.zeros((3,4),dtype=float)
Q_maxAct = np.empty((3,4),dtype=str)
Q_start = []
iter_track=[]
Actions = ["N", "S", "E", "W"]

print("Collecting experiences...")
experiences = []

for collection_episode in range(1000):  # Reduced from 5000 to 1000
    counter = 0
    terminated = False
    x = 0
    y = 0

    while counter < 20 and not terminated:
        act_index = random.randint(0, 3)
        act = Actions[act_index]

        executed_act = None
        p = random.random()
        if p < 0.1:
            if act == "N": executed_act = "W"
            elif act == "S": executed_act = "E"
            elif act == "E": executed_act = "N"
            elif act == "W": executed_act = "S"
        elif p < 0.2:
            if act == "N": executed_act = "E"
            elif act == "S": executed_act = "W"
            elif act == "E": executed_act = "S"
            elif act == "W": executed_act = "N"
        else:
            executed_act = act

        if executed_act == "N":
            x_next = x+1; y_next = y
        elif executed_act == "S":
            x_next = x-1; y_next = y
        elif executed_act == "E":
            x_next = x; y_next = y+1
        elif executed_act == "W":
            x_next = x; y_next = y-1

        if x_next < 0 or y_next < 0 or x_next >= 3 or y_next >= 4:
            x_next = x; y_next = y
        elif x_next == 1 and y_next == 1:
            x_next = x; y_next = y

        r = R[x_next][y_next]
        experiences.append((x, y, act_index, r, x_next, y_next))

        x, y = x_next, y_next
        if (x == 2 and y == 3) or (x == 1 and y == 3):
            terminated = True
        counter += 1

print(f"Collected {len(experiences)} experiences")

print("Learning from experiences...")
iterations = 0

while iterations < 5000:  # Reduced total iterations
    # OPTIMIZED: Sample a batch of experiences instead of all
    batch_size = min(1000, len(experiences))  # Process only 1000 experiences per iteration
    batch = random.sample(experiences, batch_size)

    for experience in batch:
        x, y, act_index, r, x_next, y_next = experience
        q = Qtable[x][y][act_index]
        q_max_next = np.max(Qtable[x_next][y_next])
        Qtable[x][y][act_index] = alpha * (r + gamma * q_max_next) + (1 - alpha) * q

    for i in range(3):
        for j in range(4):
            Q_maxVal[i][j] = np.max(Qtable[i][j])
            Q_maxAct[i][j] = Actions[np.argmax(Qtable[i][j])]

    if iterations % 10 == 0:
        Q_start.append(np.max(Qtable[0,0]))
        iter_track.append(iterations)

    iterations += 1

    if iterations % 500 == 0:
        print(f"Completed {iterations} iterations")


x = 0; y = 0
print(f"Final Q-value: {Q_maxVal[x][y]:.3f}")
target_x = 2; target_y = 3

step_count = 0
max_steps = 20
while not(x == target_x and y == target_y) and step_count < max_steps:
    new_act = Q_maxAct[x][y]
    print(f"({x},{y}): {new_act}")

    if new_act == "N": x = x+1
    elif new_act == "S": x = x-1
    elif new_act == "W": y = y-1
    elif new_act == "E": y = y+1

    step_count += 1


Q_start = np.array(Q_start)
plt.figure(figsize=(10, 6))
hyperparams_text = f'α={alpha}, γ={gamma}'
plt.plot(iter_track, Q_start, linewidth=2)
plt.xlabel('Iterations')
plt.ylabel('Max Q-value at (0,0)')
plt.title(f'Offline Learning (Optimized)\n{hyperparams_text}')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()