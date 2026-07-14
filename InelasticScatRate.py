import math as m
import scipy.integrate as integrate
import numpy as np
import matplotlib.pyplot as plt

theta_min = m.radians(5)
theta_max = m.radians(179)
phi_min = m.radians(0)
phi_max = m.radians(360)
E = 2.2  #GeV
L = 1*10**(34) #e/s*cm^2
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

def m_csc(theta): #cm^2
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
    y = L(x) 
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
    
    plt.plot(xVals2, slope_pts(25, xVals2)[3], color = 'black')
    plt.plot(xVals2, slope_pts(335, xVals2)[3], color = 'black')
    plt.plot(xVals2, slope_pts(85, xVals2)[3], color = 'black')
    plt.plot(xVals2, slope_pts(35, xVals2)[3], color = 'black')
    plt.plot(xVals2, slope_pts(325, xVals2)[3], color = 'black')
    plt.plot(xVals2, slope_pts(275, xVals2)[3], color = 'black')
    
    plt.plot(xVals3, slope_pts(95, xVals3)[3], color = 'black')
    plt.plot(xVals3, slope_pts(145,  xVals3)[3], color = 'black')
    plt.plot(xVals3, slope_pts(155,  xVals3)[3], color = 'black')
    plt.plot(xVals3, slope_pts(205,  xVals3)[3], color = 'black')
    plt.plot(xVals3, slope_pts(215,  xVals3)[3], color = 'black')
    plt.plot(xVals3, slope_pts(265,  xVals3)[3], color = 'black')
    
    plt.ylim(-1, 1)
    plt.plot(conv(60)[0], conv(60)[1], color = 'black')
    plt.plot(conv(120)[0], conv(120)[1], color = 'black')
    plt.plot(conv(180)[0], conv(180)[1], color = 'black')
    plt.plot(conv(240)[0], conv(240)[1], color = 'black')
    plt.plot(conv(300)[0], conv(300)[1], color = 'black')
    plt.plot(conv(0)[0], conv(0)[1], color = 'black')
    
    plt.plot(convf(60)[0], convf(60)[1], color = 'black')
    plt.plot(convf(120)[0], convf(120)[1], color = 'black')
    plt.plot(convf(180)[0], convf(180)[1], color = 'black')
    plt.plot(convf(240)[0], convf(240)[1], color = 'black')
    plt.plot(convf(300)[0], convf(300)[1], color = 'black')
    plt.plot(convf(0)[0], convf(0)[1], color = 'black')
    
    plt.ylim(-0.6, 0.6)
    plt.xlim(-0.6, 0.6)
    plt.xlabel('x (per path length, s = 1m)')
    plt.ylabel('y (per path length, s = 1m)')
    plt.title('Graph of CLAS detector acceptance')
  
def check_MC(phi, theta):
    x = np.sin(m.radians(theta)) * np.cos(m.radians(phi))
    y = np.sin(m.radians(theta)) * np.sin(m.radians(phi))
    z = np.cos(m.radians(theta))
    I,A = False, False
    s = np.sqrt(z**2 + x**2) 
    
    psi_p = np.arctan2(x,z)  #  + holding field rotation
    '''
    theta_p = np.arccos(s / (m.sqrt(1 + np.tan(psi_p)**2)))
    phi_p = np.sign(y)*np.arccos((1/np.sin(theta_p)) * np.sign(psi_p)*(s / np.sqrt(1 + np.tan(psi_p)**(-2)))) 
    x_p = np.sin(m.radians(theta_p)) * np.cos(m.radians(phi_p))
    y_p = np.sin(m.radians(theta_p)) * np.sin(m.radians(phi_p))
    z_p = np.cos(m.radians(theta_p))
'''
    psi_pp = np.arctan2(x,z) + (np.arcsin(0.3/(E)) -np.arcsin(0.3/(E_p(m.radians(theta))))) # + beam field affect, skipping prime in favor of prime prime for the rest
    theta_pp = np.arccos(s / (m.sqrt(1 + np.tan(psi_pp)**2))) 
    
    if(theta_pp>m.radians(8) and theta_pp<m.radians(35)):
        phi_pp = np.sign(y)*np.arccos((1/np.sin(theta_pp)) * np.sign(psi_pp)*(s / np.sqrt(1 + np.tan(psi_pp)**(-2)))) 
    else:
        return False
    
    if(abs(y) <= np.sin(m.radians(25)) and abs(m.degrees(psi_pp))<65): #Does it go through the aperature
        A = True
    else: 
        A = False
    
    theta_pp = m.degrees(theta_pp)
    phi_pp = m.degrees(phi_pp)
   
    x_pp = np.sin(m.radians(theta_pp)) * np.cos(m.radians(phi_pp))
    y_pp = np.sin(m.radians(theta_pp)) * np.sin(m.radians(phi_pp))
    z_pp = np.cos(m.radians(theta_pp))
   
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

    if( theta_pp>35 or theta_pp < 8 ):
        I = False
    #    print(theta_pp)
    if(True): #plotting the Monte Carlo
        if(I and A):
            plt.plot(x_pp,y_pp,'go', color = 'green')
        elif(not I and A): 
            plt.plot(x_pp,y_pp,'go', color = 'red')
    return (I and A)        

        
def MC_plot(nT, tmn, tmx, pmn, pmx):
    phi = 0
    theta = 0
    count = 0
    for i in range(nT):
        phi = np.random.uniform(pmn*10, pmx*10)/10
        theta = np.random.uniform(tmn*10, tmx*10)/10
        if(check_MC(phi, theta)):
            count += csc(m.radians(theta))*np.sin(m.radians(theta))*m.radians(tmx-tmn)*m.radians(pmx-pmn)*L
    graph_CLAS()
    plt.show()
    return count/nT

MC_plot(1000, 0, 35, 0, 360)
def bin_MC(nT, tmn, tmx, pmn, pmx):
    xVals, yVals, ratio= [] ,[], []
    rt = 1*600 # time running in s
    for theta in range(tmn, tmx, 1):
       # print(MC_plot(1000, i, i+1, 0, 359))
       phi = 0
       count = 0
       hit = 0
       for j in range(nT):
           phi = np.random.uniform(pmn, pmx)
           if(check_MC(phi, theta)):
               count += csc(m.radians(theta))*np.sin(m.radians(theta))*m.radians(1)*m.radians(pmx-pmn)*L    
               hit += 1
       yVals.append(count/nT)
       xVals.append(theta)
       ratio.append(hit/nT)
    plt.plot(xVals, ratio, color = 'b')
    plt.xlabel("Angle (beam frame)")
    plt.ylabel("Ratio of detector hits to total simulated e-")
    plt.title("Hit ratio at " + str(E) + " GeV")
    plt.show()
    return xVals, yVals

'''
    #   graph_CLAS()
  #  plt.show()
  #  plt.yscale('log')    
    plt.bar(xVals, yVals)
    plt.xlabel("angle (beam frame)")
    plt.ylabel("scattering rate(counts/sec*degree)") 
    plt.title('Scattering at ' + str(E) + 'GeV')
    
    plt.show()
    yVals2 = []
    for n in yVals:
        yVals2.append(n*rt)
  '''
     
tVals = np.arange(0, 180, 1)
pVals = np.arange(0, 180, 1)
#E = 6.6
def showShift(phi, key):
   # global E
    #E = e
    ppVals= []
    x,z= 0,0
    tpVals = []
    label = "Phi = " + str(phi)
    psi_pp = 0
    for t in range(len(tVals)): 
         x = np.sin(m.radians(tVals[t])) * np.cos(m.radians(phi))
         z = np.cos(m.radians(tVals[t]))
         psi = np.arctan2(x,z)
         s = np.sqrt(z**2 + x**2) 
         if(key == "new"):
             psi_pp = np.arctan2(x,z) + (np.arcsin(0.3/E) - np.arcsin(0.3/(E_p(m.radians(tVals[t]))))) # + beam field affect, skipping prime in favor of prime prime for the rest
         if(key == "ather"):
             psi_pp = np.arctan2(x,z) + np.arcsin(0.6/(E_p(m.radians(tVals[t])))) # + beam field affect, skipping prime in favor of prime prime for the rest
         theta_pp = np.arccos(s / (m.sqrt(1 + np.tan(psi_pp)**2)))   
         tpVals.append(m.degrees(theta_pp))
         ppVals.append( pVals[t] + m.degrees(2*(np.arcsin(0.15/E) -np.arcsin(0.15/(E_p(m.radians(tVals[t])))))))
       
    plt.plot(tVals, tpVals, label = label)
   # plt.plot(tVals, pVals, label = "Phi")
    #plt.plot(tVals, ppVals, label = "Phi shifted")

def plotShift(key):
    plt.clf()
    for p in range(0, 181, 90):
        showShift(p, key) 
    plt.legend()
    plt.xlabel("incoming theta")
    plt.ylabel("Shifted theta")
    plt.plot(tVals, len(tVals)*[8], '--', color = 'k')
    plt.plot(tVals, len(tVals)*[35], '--', color = 'k')
    if(key == "new"):
        plt.title("(new)Theta shift at "+ str(E))
    if(key == "other"):
        plt.title("(other)Theta shift at "+ str(E))
#    plt.ylim(0, 40)
   # plt.xlim(25, 35)
   # plt.plot()
    plt.show()
'''
plotShift("new")
plotShift("other")
E = 4.4 
plotShift("new")
plotShift("other")
E = 6.6 
plotShift("new")
plotShift("other")
  '''
def shift(Ep):
    return np.arcsin(0.3/E)*180/np.pi
E = 2.2
print(shift(E_p(np.radians(30))))
E = 4.4
print(shift(E_p(np.radians(30))))
E = 6.6
print(shift(E_p(np.radians(30))))
E = 11
print(shift(E_p(np.radians(30))))


'''    
def plot_An(filename, tmn, tmx, amn, amx):
    plt.clf()
    theta, cent, high, low = np.loadtxt(filename, unpack = True)
    global E
    
    E = float(int(filename[2:3])+ int(filename[3:4])*0.1)
   # plotShift()
    x, y = bin_MC(5000, tmn, tmx, 0, 359) 
    plt.plot(theta, cent)
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink')   
    plt.fill_between(x, -1*np.sqrt(y)**(-1), np.sqrt(y)**(-1))
    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(tmn, tmx)
    plt.ylim(amn, amx)
    plt.xlabel('theta')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV')
    plt.show()    
'''
def plot_An(filename1, filename2,amn, amx, rt):
    plt.clf()
    theta, cent, high, low = np.loadtxt(filename1, unpack = True)
    tVals, rcVals = np.loadtxt(filename2, unpack = True)
    cVals= rcVals * rt 
    global E
    E = float(int(filename1[2:3])+ int(filename1[3:4])*0.1)
    plt.bar(tVals, cVals)
    plt.title('Scattering at ' + str(E) + 'GeV')
    plt.xlabel('Angle (beam frame)')
    plt.ylabel('Scattering rate (counts/second * degree) ')
    plt.yscale('log')
    plt.show()
    plt.clf()
    plt.plot(theta, cent)
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink', label = "Theorerical Uncertatinies")    
    plt.errorbar(tVals, [0] * len(cVals), yerr = 100*cVals**(-1/2), fmt = 'o', capsize= 2, label = 'Statistcial uncertainties')
    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(np.min(tVals), 32.5)
    plt.ylim(amn, amx)
    plt.xlabel('Angle (beam frame)')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV')
    plt.legend()
    plt.show()    
    
def plotCR(filename):
      tVals, cVals = np.loadtxt(filename, unpack = True) 
      global E
      E = float(int(filename[0:1])+ int(filename[1:2])*0.1)
      
      plt.yscale('log')    
      plt.bar(tVals, cVals)
      plt.xlabel("Angle (beam frame)")
      plt.ylabel("scattering rate(counts/sec*degree)") 
      
      plt.title('Scattering at ' + str(E) + ' GeV')
      plt.show()
    

def plot_AnB(filename1,filename2, amn, amx, rt):
    plt.clf()
    theta, cent, high, low = np.loadtxt(filename1, unpack = True)
    global E
    E = float(int(filename1[2:3])+ int(filename1[3:4])*0.1)
    tVals, rcVals = np.loadtxt(filename2, unpack = True)
    cVals= rcVals * rt
    dA, mdA = [], []
    for n in range(len(tVals)):
        dA.append(( 100*np.sqrt(  ( (3*0.04/7)*(E_p(m.radians(tVals[n])))+1)/cVals[n]))/0.6)
    plt.plot(theta, cent)
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink', label = 'Theoretical uncertainties')  
    plt.errorbar(tVals, [0]*len(tVals), yerr = dA, fmt = 'o', capsize = 2, label = 'Statistical uncertainties')
    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(7, 32.5)
    plt.ylim(amn, amx)
    plt.xlabel('Angle (beam frame)')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV with background' )
    plt.legend()
    plt.show()    

def plot_AnBS(filename1,filename2, amn, amx, rt):
    plt.clf()
    ds = 0.001
    theta, cent, high, low = np.loadtxt(filename1, unpack = True)
    global E
    E = float(int(filename1[2:3])+ int(filename1[3:4])*0.1)
    tVals, rcVals = np.loadtxt(filename2, unpack = True)
    cVals= rcVals * rt
    dA, mdA = [], []
    for n in range(len(tVals)):
        dA.append(  100*(1/0.6)*np.sqrt( ds**2 +   ((0.08*3/14)*(E_p(m.radians(tVals[n])))+1)/cVals[n]))
    plt.plot(theta, cent)
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink', label = 'Theoretical uncertainties')  
    plt.errorbar(tVals, [0]*len(tVals), yerr = dA, fmt = 'o', capsize = 2, label = 'Experimental uncertainties')
    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(7, 32.5)
    plt.ylim(amn, amx)
    plt.xlabel('Angle (beam frame)')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV with background & systematics' )
    plt.legend()
    plt.show()    


'''
E = 2.2
tData2, cData2 = bin_MC(5000, 7,36, 0, 360)
f2 = open('22Data.txt', 'w')
np.savetxt('22Data.txt', np.c_[tData2, cData2])

E = 4.4
tData4, cData4 = bin_MC(5000, 7,36, 0, 360)
f4 = open('44Data.txt', 'w')
np.savetxt('44Data.txt', np.c_[tData4, cData4])

E = 6.6
tData6, cData6 = bin_MC(5000, 7,36, 0, 360)
f6 = open('66Data.txt', 'w')
np.savetxt('66Data.txt', np.c_[tData6, cData6])
'''
#plotCR("22Data.txt")
#plotCR("44Data.txt")
#plotCR("66Data.txt")
rt = 1*60*60*24*7

'''
plot_AnB("An22.txt","22Data.txt", -0.5, 1, rt)

plot_AnB("An44.txt","44Data.txt", -2, 4, rt)
plot_AnB("An66.txt","66Data.txt", -5, 8, rt)

plot_An("An66.txt","66Data.txt", -1, 5, rt)
plot_AnB("An66.txt","66Data.txt", -1,5, rt)

plot_AnB("An22.txt","22Data.txt", -0.5, 0.7, rt)
'''
'''
plot_AnBS("An22.txt","22Data.txt", -0.5, 0.7, rt)
plot_AnBS("An44.txt","44Data.txt", -1.5, 3.5, rt)
plot_AnBS("An66.txt","66Data.txt", -6, 6, rt)
'''