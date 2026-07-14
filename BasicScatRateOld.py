import math as m
import scipy.integrate as integrate
import numpy as np
import matplotlib.pyplot as plt

theta_min = m.radians(5)
theta_max = m.radians(179)
phi_min = m.radians(0)
phi_max = m.radians(360)
E = 2.2  #GeV
L = 5 *10**(34) #e/s*cm^2
m_p = 0.938 #MeV -> GeV
alpha = 1/137
xVals = np.arange(1, 179, 0.1)
mu_p = 2.79
B = 2 #Tm for the whole target, half for the incoming and outgoing, 
#leads to a 0.3 rad/GeV shift in psi to the left

def E_p(theta):
    return (E*m_p)/(m_p + E*(1-np.cos(theta)))  
  
def Q2(theta):
    return 2*E*E_p(theta)*(1-np.cos(theta))

def Tau(theta):
    return Q2(theta)/(4 * m_p**2)
     
def GE(theta):
    return (1 + (Q2(theta)/0.71))**(-2)

def GM(theta):
    return GE(theta)*mu_p
            
def ep(theta):
    return (1 + 2*(1+Tau(theta))*np.tan(theta/2)**2)**(-1)

def m_csc(theta):#cm^2
    return ( ((1.98*10**(-14))**2) * alpha**2 * E_p(theta) * np.cos(theta/2)**2)/(4*E**3 * (np.sin(theta/2))**4)
    
def csc(theta):
    return m_csc(theta)*((1+Tau(theta))**(-1))*(GE(theta)**2 + (Tau(theta)/ep(theta))*GM(theta)**2)

def rate(theta_mi, theta_ma):
    func = lambda theta: csc(theta)*L*np.sin(theta)*2*np.pi*(3/17)
    return integrate.quad(func, m.radians(theta_mi), m.radians(theta_ma))

def m_rate(theta_mi, theta_ma):
    func = lambda theta: m_csc(theta)*L*np.sin(theta)*2*np.pi*(3/17)
    return integrate.quad(func, m.radians(theta_mi), m.radians(theta_ma))

def binning(theta_m):
    yVals = []
    xVals2 = []
    func = lambda theta: csc(theta)*L*np.sin(theta)*2*np.pi
    for i in range(theta_m, 40, 2):
        yVals.append(integrate.quad(func, m.radians(i), m.radians(i+2))[0]*604800)
        xVals2.append(i)
    plt.yscale("log")
    plt.bar(xVals2, yVals)
     
''' attempt at Monte Carlo
 theta max = 53, segments +/- 25: 0,60,120,180,240,300
 x= cos(phi)sin(theta)
 y = sin(phi)sin(theta)
z= cos(theta)
 
So there are 12 edges

use point slope formula to plot a graph that represents the slices and then make them inequalities to determine hits 
in the Monte Carlo
Do lims om theta in the MC, not the graph
at pinch phi range = +/- (25(theta - 8)/8)
phi  = 25/8(theta - 8), on theta = [8,16]
'''    

def slope_pts(p1, x):
    import math as m
    t1 = 35
    t2 = 16
    p1 = m.radians(p1)
    t1 = m.radians(t1)
    x1 = np.sin(t1)*np.cos(p1)
    y1 = np.sin(t1)*np.sin(p1)
    m = np.tan(p1)
    L = lambda x:  m* (x - x1) + y1  
    y= L(x) 
    return m, x1, y1, y, L
def conv(n):
    xL = []
    yL= []
    t1 = np.arange(8, 16, 0.1)
    for i in t1:
        xL.append(np.sin(m.radians(i))*np.cos(m.radians((25/8)*(i-8)+n)))
        yL.append(np.sin(m.radians(i))*np.sin(m.radians((25/8)*(i-8)+n)))
    return xL, yL
def convf(n):
    xL = []
    yL= []
    t1 = np.arange(8, 16, 0.1)
    for i in t1:
        xL.append(np.sin(m.radians(i))*np.cos(m.radians((25/8)*(i-8)+n)))
        yL.append(-1*np.sin(m.radians(i))*np.sin(m.radians((25/8)*(i-8)+n)))
    return xL, yL
def graph_CLAS():
            
    xVals2 = np.arange(0,1,0.1)
    xVals3 = np.arange(-1,0.1,0.1)
    
    plt.plot(xVals2, slope_pts(25, xVals2)[3])
    plt.plot(xVals2, slope_pts(335, xVals2)[3])
    plt.plot(xVals2, slope_pts(85, xVals2)[3])
    plt.plot(xVals2, slope_pts(35, xVals2)[3])
    plt.plot(xVals2, slope_pts(325, xVals2)[3])
    plt.plot(xVals2, slope_pts(275, xVals2)[3])
    
    plt.plot(xVals3, slope_pts(95, xVals3)[3])
    plt.plot(xVals3, slope_pts(145,  xVals3)[3])
    plt.plot(xVals3, slope_pts(155,  xVals3)[3])
    plt.plot(xVals3, slope_pts(205,  xVals3)[3])
    plt.plot(xVals3, slope_pts(215,  xVals3)[3])
    plt.plot(xVals3, slope_pts(265,  xVals3)[3])
    
    plt.ylim(-1, 1)
    plt.plot(conv(60)[0], conv(60)[1])
    plt.plot(conv(120)[0], conv(120)[1])
    plt.plot(conv(180)[0], conv(180)[1])
    plt.plot(conv(240)[0], conv(240)[1])
    plt.plot(conv(300)[0], conv(300)[1])
    plt.plot(conv(0)[0], conv(0)[1])
    
    plt.plot(convf(60)[0], convf(60)[1])
    plt.plot(convf(120)[0], convf(120)[1])
    plt.plot(convf(180)[0], convf(180)[1])
    plt.plot(convf(240)[0], convf(240)[1])
    plt.plot(convf(300)[0], convf(300)[1])
    plt.plot(convf(0)[0], convf(0)[1])
    
  #  MC_plot(10)
    check_MC(20,0)
    plt.ylim(-0.7, 0.7)
    plt.xlim(-0.7, 0.7)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Graph of CLAS detector acceptance')
    plt.show() 

def check_MC(phi, theta):
    x = np.sin(m.radians(theta)) * np.cos(m.radians(phi))
    y = np.sin(m.radians(theta)) * np.sin(m.radians(phi))
    z = np.cos(m.radians(theta))
    I,A = False, False
    #First it has to get through the aperature
    psi = np.arctan2(x,z)
    s = np.sqrt(z**2 + x**2) 
    
    psi_p = np.arctan2(x,z)  #  + holding field rotation
    theta_p = np.arccos(s / (m.sqrt(1 + np.tan(psi_p)**2)))
    phi_p = np.sign(y)*np.arccos((1/np.sin(theta_p)) * np.sign(psi_p)*(s / np.sqrt(1 + np.tan(psi_p)**(-2)))) 
    
    x_p = np.sin(m.radians(theta_p)) * np.cos(m.radians(phi_p))
    y_p = np.sin(m.radians(theta_p)) * np.sin(m.radians(phi_p))
    z_p = np.cos(m.radians(theta_p))

    psi_pp = np.arctan2(x,z) - 0.3*(E_p(m.radians(theta_p) -E)) # + beam field affect, skipping prime in favor of prime prime for the rest
 #   print(psi)
    
    if(abs(y) <= np.sin(m.radians(25)) and abs(m.degrees(psi_pp))<65):
        A = True
    else: 
        A = False

    # keep both the original and shifted for graphing

    #Correct theta and psi for the shift in phi and then back to x,y,z
#    print(m.sqrt(s**2 / (1 - np.tan(m.radians(psi))**2)))
 #   print((1/np.sin(theta)) * np.sqrt(s**2 / (1 - 1/np.tan(m.radians(psi))**2)))
  
    # theta = np.arccos(temp) #this is the rare occassion that theta is in rad
    theta_pp = np.arccos(s / (m.sqrt(1 + np.tan(psi_pp)**2)))
   
    phi_pp = np.sign(y)*np.arccos((1/np.sin(theta_pp)) * np.sign(psi_pp)*(s / np.sqrt(1 + np.tan(psi_pp)**(-2)))) 
    
    theta_pp = m.degrees(theta_pp)
    phi_pp = m.degrees(phi_pp)
   # print(theta, phi)
   
    x_pp = np.sin(m.radians(theta_pp)) * np.cos(m.radians(phi_pp))
    y_pp = np.sin(m.radians(theta_pp)) * np.sin(m.radians(phi_pp))
    z_pp = np.cos(m.radians(theta_pp))

    
   #Skip aperature test 
  #  A = True
   #Then hit the target
    
   
    if(theta_pp>8 and theta_pp<16):
        r = (25/8)*(theta_pp-8)
    else:
        r = 25
    
    dets = [300,0,60,120,180,240]
    for i in range(3):
        L1 = slope_pts(dets[i] + r, 0)[4]
        L2 = slope_pts(dets[i] - r, 0)[4]
        if(L1(x_pp) > y_pp and L2(x_pp) < y_pp):
            I = True
    for i in range(3,6):
        L1 = slope_pts(dets[i] + r, 0)[4]
        L2 = slope_pts(dets[i] - r, 0)[4]
        if(L1(-1*x_pp) > y_pp and L2(-1*x_pp) < y_pp):
            I = True

    if(theta_pp>35 or theta_pp < 8 ):
        I = False
    #    print(theta_pp)
    if(False):
        if(I and A):
            plt.plot(x_pp,y_pp,'go', color = 'green')
            print('hit')
        elif(not I and A): 
            plt.plot(x_pp,y_pp,'go', color = 'red')
            print('miss')
    return I and A        

        
def MC_plot(nT, tmn, tmx, pmn, pmx):
    phi = 0
    theta = 0
    count = 0
    for i in range(nT):
        phi = np.random.uniform(pmn*10, pmx*10)/10
        theta = np.random.uniform(tmn*10, tmx*10)/10
        if(check_MC(phi, theta)):
            count += csc(m.radians(theta))*np.sin(m.radians(theta))*m.radians(tmx-tmn)*m.radians(pmx-pmn)*L*(3/17)  
   # graph_CLAS()
    plt.show()
 #   print(count/nT)
    return count/nT

yVals = []        
xVals = []
#I am concerned that there is a problem with this function and therefore everything following it
def bin_MC():
    rt = 3600 # time running in s
    for i in range(8, 35, 1):
       # print(MC_plot(1000, i, i+1, 0, 359))
        yVals.append(MC_plot(1000, i, i+1, 0, 359))
        xVals.append(i)
    plt.yscale('log')    
    plt.bar(xVals, yVals)
    plt.xlabel("angle(beam frame)")
    plt.ylabel("scattering rate(counts/sec)") 
    plt.title('Scattering at ' + str(E) + 'GeV')
    plt.show()
    yVals2 = []
    for n in yVals:
        yVals2.append(n*rt)
    return xVals, yVals2

def plot_An(filename):
    plt.clf()
    theta, cent, high, low = np.loadtxt(filename, unpack = True)
    global E
    E = float(int(filename[2:3])+ int(filename[3:4])*0.1)
    x, y = bin_MC() 
    plt.plot(theta, cent)
    plt.fill_between(x, -1*np.sqrt(y)**(-1), np.sqrt(y)**(-1))
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink')
    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(8, 36)
    plt.xlabel('theta')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV')
#    plt.plot(x, [0]*len(x), 'ok', color ='green')
    plt.show()    
    
#plot_An("An22.txt")
#plot_An("An44.txt")

#MC_plot(1000, 0, 35, 0, 359)
#plot_An("An66.txt")

def plot_AnB(filename, amn, amx):
    plt.clf()
    theta, cent, high, low = np.loadtxt(filename, unpack = True)
    global E
    E = float(int(filename[2:3])+ int(filename[3:4])*0.1)
    x, y = bin_MC() 
    plt.plot(theta, cent)
    dA, mdA = [], []
    for n in range(len(x)):
        dA.append((  np.sqrt(  ( (14*0.04/1.5)*(E_p(m.radians(x[n])))+1)/y[n] ))/0.6)
        mdA.append((  -1*np.sqrt(  ( (14*0.04/1.5)*(E_p(m.radians(x[n])))+1)/y[n] ))/0.6)
        
    plt.fill_between(x, mdA, dA)
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink')
    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(8, 35)
    plt.ylim(amn, amx)
    plt.xlabel('theta')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV  bg' )
#    plt.plot(x, [0]*len(x), 'ok', color ='green')
    plt.show()    
    
#plot_AnB("An22.txt", -0.4, 1.2)
plot_AnB("An44.txt", -0.5, 3.5)
#plot_AnB("An66.txt", -1, 4)

















