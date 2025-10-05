import random

import numpy as np
from matplotlib import pyplot as plt

alpha = 0.01
gamma = 0.9
epsilon = 0.9
epsilon_initial = epsilon
epsilon_decay = 0.99
R = np.full((3,4),-0.04)
R[2,3] = 1
R[1,3] = -1
Qtable = np.zeros((3,4,4),dtype=float)
Q_maxVal = np.zeros((3,4),dtype=float)
Q_maxAct = np.empty((3,4),dtype=str)
Q_start = []
iter_track=[]
Actions = ["N", "S", "E", "W"]
iterations = 0

while iterations < 10000:

    counter = 0
    terminated = False
    x=0
    y=0

    while counter < 20 and not terminated:

        act = None
        act_index = None
        x_next = None
        y_next = None
        k = random.random()
        if k<epsilon:
            act_index = random.randint(0,3)
            act= Actions[act_index]
        else:
            act_index = np.argmax(Qtable[x][y])
            act = Actions[act_index]

        executed_act = None
        p = random.random()
        if p <0.1:

            if act  == "N":
               executed_act = "W"
            elif act == "S":
                executed_act = "E"
            elif act == "E":
                executed_act = "N"
            elif act == "W":
                executed_act = "S"

        elif p<0.2:

            if act == "N":
                executed_act = "E"
            elif act == "S":
                executed_act = "W"
            elif act == "E":
               executed_act = "S"
            elif act == "W":
                executed_act = "N"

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

        if x_next< 0 or y_next< 0 or x_next>=3 or y_next>=4:
            x_next =x; y_next =y
        elif x_next ==1 and y_next ==1:
            x_next = x; y_next = y

        r = R[x_next][y_next]
        q = Qtable[x][y][act_index]
        q_max_next = np.max(Qtable[x_next][y_next])
        Qtable[x][y][act_index] = alpha*(r+gamma*q_max_next) + (1-alpha)*q
        Q_maxVal[x][y] = np.max(Qtable[x][y])
        Q_maxAct[x][y] = Actions[np.argmax(Qtable[x][y])]

        x,y = x_next, y_next
        if (x == 2 and y == 3) or (x==1 and y==3):
            terminated = True
        counter += 1
    if iterations % 10 == 0:  # Record every 10 iterations to reduce data size
        Q_start.append(np.max(Qtable[0,0]))
        iter_track.append(iterations)
    iterations += 1
    epsilon = max(0.1,0.99*epsilon)


x = 0;y=0
print(Q_maxVal[x][y])
target_x = 2
target_y = 3
while not(x==target_x and y==target_y):
    new_act = Q_maxAct[x][y]
    print(new_act)
    if new_act== "N":
        x = x+1
    elif new_act== "S":
        x= x-1
    elif new_act== "W":
        y = y-1
    elif new_act== "E":
        y = y+1

Q_start=np.array(Q_start)
plt.figure(figsize=(10, 6))
hyperparams_text = f'Hyperparameters: α={alpha}, γ={gamma}, ε₀={epsilon_initial}, ε_decay={epsilon_decay}'

plt.plot(iter_track, Q_start, linewidth=2)
plt.xlabel('Iterations')
plt.ylabel('Max Q-value at (0,0)')
plt.title(f'Maximum Q-value for Starting Position (0,0)\n{hyperparams_text}', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()

# Save the plot
plt.savefig('max_q_value_evolution.png', dpi=300, bbox_inches='tight')
plt.show()








