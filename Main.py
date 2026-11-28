from PSO import PSO
from MFO import MFO
from MFO_CH import MFO_CH
from SSA import SSA
import numpy
import random
import copy
import math
from numpy import sum, pi, exp, sqrt, cos
import matplotlib.pyplot as plt
import statistics

def column_sum(lst, AveIndex):
    return [sum(i) / AveIndex for i in zip(*lst)]

def Fitness(Vector, ETC):
    m = len(ETC[0])
    n = len(ETC)
    Scheduling = [int(Vector[i] * (math.pow(2, 16))) % n for i in range(len(Vector))]

    A = dict()
    for i in range(m):
        task = i
        VM = Scheduling[i]
        if VM in A.keys():
            A[VM].append(task)
        else:
            A[VM] = [task]

    makespan = 0
    for a in A:
        TaskList = A[a]
        AVT = sum(ETC[a][task] for task in TaskList)
        makespan = max(makespan, AVT)

    return makespan

# Parameters
n = 32
m = 100
Dim = m #no of task
lb = [-100] * Dim
ub = [100] * Dim
objf = Fitness
verbose = True
Max_iter = 110
pop_size = 100
AvgIndex = 5

# Generate random vector A
A = [random.random() for _ in range(Dim)]


#Calling loop for fixed number of times.
BP1 = 0; BP2 = 0; BP3 = 0; BP4 = 0; BP5 = 0; BP6 = 0; BP7 = 0; BP8 = 0; 
BF1 = float('inf'); BF2 = float('inf'); BF3 = float('inf')
BF4 = float('inf'); BF5 = float('inf'); BF6 = float('inf')
BF7 = float('inf'); BF8 = float('inf'); BF9 = float('inf')
BF10 = float('inf'); BF11 = float('inf'); BF12 = float('inf'); BF13 = float('inf')
BFL1 = []; BFL2 = []; BFL3 = []; BFL4 = []; BFL5 = []; BFL6 = []; BFL7 = []; BFL8 = []; BFL9 = []; BFL10 = []; BFL11 = []; BFL12 = []; BFL13 = []
AF1=[]; AF2=[]; AF3=[]; AF4=[]; AF5=[]; AF6=[]; AF7=[]; AF8=[]; AF9=[]; AF10=[]; AF11=[]; AF12=[]; AF13=[]
Loss1 =[]; Loss2 =[]; Loss3 =[]; Loss4 =[]
Loss5 =[]; Loss6 =[]; Loss7 =[]; Loss8 =[]
Loss9 =[]; Loss10 =[]; Loss11 =[]; Loss12 =[]; Loss13 =[]
BLoss1 =[]; BLoss2 =[]; BLoss3 =[]; BLoss4 =[]
BLoss5 =[]; BLoss6 =[]; BLoss7 =[]; BLoss8 =[]
BLoss9 =[]; BLoss10 =[]; BLoss11 =[]; BLoss12 =[]; BLoss13 =[]

for i in range(AvgIndex):
    #creating VM MIPS randomly
    list_VM=[]
    for i in range(n):
        list_VM.append(random.randint(2000,20000))

    #create task MI randomly
    list_task=[]
    for j in range(m):
        list_task.append(random.randint(100000,600000))

    #Generating ETC
    ETC = []
    for i in range(n):
        temp = []
        for j in range(m):
            temp.append(int(list_task[j]/list_VM[i]))
        ETC.append(copy.deepcopy(temp))
        

    ##Calling HGS for 8 Transfer Functions
    print("Calling MFO")
    md1 = MFO(objf,lb,ub,Dim, pop_size,Max_iter, ETC)
    best_fit1=md1.best
    best_pos1=md1.bestIndividual
    #best_pos1, best_fit1, list_loss1 = md1.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss1.append(list(md1.convergence))
    AF1.append(best_fit1)
    if best_fit1 < BF1:
        BF1 = best_fit1
        BP1 = best_pos1
        BLoss1 = md1.convergence
                
    print("Calling CHAMFO")
    md2 = MFO_CH(objf,lb,ub,Dim, pop_size,Max_iter, ETC)
    best_fit2=md2.best
    best_pos2=md2.bestIndividual
    #best_pos2, best_fit2, list_loss2 = md2.convergence
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss2.append(list(md2.convergence))
    AF2.append(best_fit2)
    if best_fit2 < BF2:
        BF2 = best_fit2
        BP2 = best_pos2
        BLoss2 = md2.convergence
        
        
    print("Calling SSA")
    md3 = SSA(objf,lb,ub,Dim, pop_size,Max_iter, ETC)
    best_fit3=md3.best
    best_pos3=md3.bestIndividual
    #best_pos3, best_fit3, list_loss3 = md3.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss3.append(list(md3.convergence))
    AF3.append(best_fit3)
    if best_fit3 < BF3:
        BF3 = best_fit3
        BP3 = best_pos3
        BLoss3 = md3.convergence

    print("Calling PSO")
    md4 = PSO(objf,lb,ub,Dim, pop_size,Max_iter, ETC)
    best_fit4=md4.best
    best_pos4=md4.bestIndividual
    #best_pos4, best_fit4, list_loss4 = md4.train()
    # return : the global best solution, the fitness of global best solution and the loss of training process in each epoch/iteration
    Loss4.append(list(md4.convergence))
    AF4.append(best_fit4)
    if best_fit4 < BF4:
        BF4 = best_fit4
        BP4 = best_pos4
        BLoss4 = md4.convergence

Loss1 = column_sum(Loss1, AvgIndex)
MF1 = statistics.mean(Loss1)
SD1 = statistics.stdev(Loss1)

Loss2 = column_sum(Loss2, AvgIndex)
MF2 = statistics.mean(Loss2)
SD2 = statistics.stdev(Loss2)


Loss3 = column_sum(Loss3, AvgIndex)
MF3 = statistics.mean(Loss3)
SD3 = statistics.stdev(Loss3)

Loss4 = column_sum(Loss4, AvgIndex)
MF4 = statistics.mean(Loss4)
SD4 = statistics.stdev(Loss4)


print("MFO", "Mean=", MF1, "SD=", SD1)
print("CHAMFO", "Mean=", MF2, "SD=", SD2)
print("SSA", "Mean=", MF3, "SD=", SD3)
print("PSO", "Mean=", MF4, "SD=", SD4)



#convergence curve

y = list(range(1, Max_iter+1-10))
plt.ylabel('Makespan', fontsize=12, fontweight = 'bold')
plt.xlabel('Generations', fontsize=12, fontweight = 'bold')

plt.plot(y, Loss1[10:])
plt.plot(y, Loss2[10:])
plt.plot(y, Loss3[10:])
plt.plot(y, Loss4[10:])

plt.title( 'Covergence Curve', fontsize=12, fontweight = 'bold')
plt.legend(['MFO', 'CHAMFO','SSA','PSO'])
plt.show()

#Best convergence curve
y = list(range(1, Max_iter+1-10))
plt.ylabel('Makespan', fontsize=12, fontweight = 'bold')
plt.xlabel('Generations', fontsize=12, fontweight = 'bold')

plt.plot(y, list(BLoss1)[10:])
plt.plot(y, list(BLoss2)[10:])
plt.plot(y, list(BLoss3)[10:])
plt.plot(y, list(BLoss4)[10:])

plt.title( 'Best Covergence Curve', fontsize=12, fontweight = 'bold')
plt.legend(['MFO', 'CHAMFO','SSA','PSO'])
plt.show()
