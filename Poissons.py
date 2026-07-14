import numpy as np
from numpy import random
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

N = 3
phi = 0
A = 0.0001
cnts = []
phis = []  
E = 6.6
m_p = 0.938
alpha = 1/137
mu_p = 2.79
A_vars= []
L = 1*10**(34) #e/s*cm^2
  
def GE(theta):
    return (1 + (Q2(theta)/0.71))**(-2)

def GM(theta):
    return GE(theta)*mu_p
def E_p(theta):
    return (E*m_p)/(m_p + E*(1-np.cos(theta)))  
def Q2(theta):
    return 2*E*E_p(theta)*(1-np.cos(theta))
def Tau(theta):
    return Q2(theta)/(4 * m_p**2)
def ep(theta):
    return (1 + 2*(1+Tau(theta))*np.tan(theta/2)**2)**(-1)
def m_csc(theta): #cm^2
    return ( ((1.98*10**(-14))**2) * alpha**2 * E_p(theta) * np.cos(theta/2)**2)/(4*E**3 * (np.sin(theta/2))**4)
def csc(theta):
    
    #return m_csc(theta)*((1+Tau(theta))**(-1))*(GE(theta)**2 + (Tau(theta)/ep(theta))*GM(theta)**2)
    return 10**(-33)
#Read the file from MakePoints.py
'''
phis, thetas = np.loadtxt('LessPts.txt', unpack = True)
rt=1 
pts = []
for i in range(len(phis)):
    pts.append((int(phis[i]), int(thetas[i])))
  '''  
tmp = 0
cnts_pp = 0
pps  =[]
l =1


def make_exp(file, t, rt):
    phis, thetas = np.loadtxt(file, unpack = True)
    pts = []
    for i in range(len(phis)):
        pts.append((int(phis[i]), int(thetas[i])))
    cnts_pp = 0
    tmp = 0
    cnts = []
    pps = []
    l_pts=pts # sorted by theta
   # print(l_pts[0][1])
    for i in range(len(l_pts)):
        if(l_pts[i][1] == t):
      #      print(t)
            l = (1+A*np.cos(np.radians(l_pts[i][0])))*np.radians(9)*np.sin(np.radians(t))*rt*L*csc(np.radians(t))
                
            cnts.append(random.poisson(lam  = l))
            pps.append(l_pts[i][0])
    #plt.scatter(pps, cnts)
    #plt.ylim(240000, 260000)
    return pps, cnts

#    return (1+A1*np.cos(np.radians(phi)))*np.radians(9)*np.sin(np.radians(t))*rt*L*csc(np.radians(t))
'''
def func2(p2, A2):
    arr = np.array([(1+A2 *np.cos(np.radians(p2))) * np.radians(9)*np.sin(np.radians(theta))*rt*L*csc(np.radians(theta))], dtype = 'float64')
    arr = arr.flatten()
    return arr
'''
def get_dA(file, t, rt): 
    guess = 0.001
    pps, cnts = make_exp(file, t, rt)
    
    func = lambda p2, A2: np.array([(1+A2 *np.cos(np.radians(p2))) * np.radians(9)*np.sin(np.radians(t))*rt*L*csc(np.radians(t))], dtype = 'float64').flatten()
   
    popt, pcov = curve_fit(func, pps, cnts, p0 = guess)
    pData = np.arange(0,360,1)
    fData = func(pData, *popt)
    ''' This seems useless, may have just been a tester
    plt.scatter(pps, cnts)
    plt.plot(pData, fData)
    plt.show()
    print(pcov)
    '''
    return popt, sum(cnts)
def plots(file): #plots the asymmetry uncertainty for the accepted coordinate file over a ~100 days
    tmin = 10
    tmax = 32
    for t in range(tmin,tmax, 3):
        A_std = []
        events = [] 
        ensemble_size = 20 #number of experiments simulated per runtime
        cnts  = [] #counts total
        rts=[] #run times in days
        for rt in range(1,10000000, 500000):
            As = []
            rts.append(rt/(3600*24)) 
            for e in range(ensemble_size):
                A, cnt = get_dA(file, t, rt)
                As.append(A)
                cnts.append(cnt)
            A_std.append(np.std(As))
            events.append(np.mean(cnts)) #change this to be more accurate
        plt.plot(rts, A_std, label = ' Theta = ' + str(t))
        plt.yscale('log')        
    plt.legend()
    plt.xlabel("Days")
    plt.ylabel("Standard deviation in A_n")
    if file == 'FullPhiPts.txt':
        plt.title('Full phi range at ' + str(E) + " GeV")
    else:
        plt.title('Partial phi range at '  + str(E) + " GeV")
    plt.show()  
    
plt.clf()
TimeBootStrap = True
if (TimeBootStrap):
    plots('FullPhiPts.txt') #with all 6 sectors 
    plots('LessPhiPts.txt') #with the left sector turned off 
#get_dA('LessPhiPts.txt', 13, 100000)