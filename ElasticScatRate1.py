import math as m
import scipy.integrate as integrate
import numpy as np
import matplotlib.pyplot as plt
import warnings 
from scipy.optimize import curve_fit
import random

E = 6.6  #GeV
L = 10**(34) #e/s*cm^2
Lp = L*3/17
m_p = 0.938 #MeV -> GeV
alpha = 1/137
xVals = np.arange(1, 179, 0.1)
mu_p = 2.79
B = 5 *E/11  #T, 5 is the default when running at 11 GeV, 
l = 0.2 #m, radius of the magnetic field
#leads to a 0.3 rad/GeV shift in psi to the left

ShowCLASPlot=False #Show the Monte Carlo graph 


#make it so every function gets input in radians because the inconsistency is driving me nuts
def E_p(theta): #Post-scattering electron energy, needs input in rad
    return (E*m_p)/(m_p + E*(1-np.cos(theta)))  
  
def Q2(theta): #Energy exchanged squared
    return 2*E*E_p(theta)*(1-np.cos(theta))

def Tau(theta):
    return Q2(theta)/(4 * m_p**2)
     
def GE(theta): #Proton eletric form factor
    return (1 + (Q2(theta)/0.71))**(-2)

def GM(theta): #Proton magnetic form factor
    return GE(theta)*mu_p
            
def ep(theta): 
    return (1 + 2*(1+Tau(theta))*np.tan(theta/2)**2)**(-1)

def m_csc(theta):#Mott cross section, with prefactor to convert to cm^2. Needs input in rad
    return ( ((1.98*10**(-14))**2) * alpha**2 * E_p(theta) * np.cos(theta/2)**2)/(4*E**3 * (np.sin(theta/2))**4)
    
def csc(theta):
    return m_csc(theta)*((1+Tau(theta))**(-1))*(GE(theta)**2 + (Tau(theta)/ep(theta))*GM(theta)**2)

def rate(theta): #this has to have inputs from iterations over integer theta and phi
    #consider this as the symmetric rate function, to be modified by the asymetry later
    return csc(theta)*np.radians(1)*np.radians(1) * Lp *np.sin(theta)

def m_rate(theta_mi, theta_ma): #Scattering rate in counts/sec 
    func = lambda theta: m_csc(theta)*L*np.sin(theta)*2*np.pi*(3/17)
    return integrate.quad(func, theta_mi,theta_ma)

def binning(theta_m): #Basic binning scheme for count rate from a min theta to 40, outdated
    yVals = []
    xVals2 = []
    func = lambda theta: csc(theta)*L*np.sin(theta)*2*np.pi
    for i in range(theta_m, 40, 2):
        yVals.append(integrate.quad(func, m.radians(i), m.radians(i+2))[0]*604800) #one week in seconds
        xVals2.append(i)
    plt.yscale("log")
    plt.bar(xVals2, yVals)
     
''' attempt at Monte Carlo
 theta max = 53, segments +/- 25: 0,60,120,180,240,300
 x= cos(phi)sin(theta)
 y = sin(phi)sin(theta)
z= cos(theta) 

use point slope formula to plot a graph that represents the slices and then make them inequalities to determine hits 
in the Monte Carlo
Do lims om theta in the MC, not the graph
at pinch phi range = +/- (25(theta - 8)/8)
phi  = 25/8(theta - 8), on theta = [8,16]
'''    

def slope_pts(p1, x): #Some phi and x position to define the line, phi comes in as rad
    x1 = np.sin(np.radians(35))*np.cos(p1)
    y1 = np.sin(np.radians(35))*np.sin(p1)
    m = np.tan(p1)  
    L = lambda x:  m*(x - x1) + y1  #function represeting the boundary of a wedge 
    y = L(x) 
    return m, x1, y1, y, L
def conv(n): 
    xL,yL1, yL2= [], [], []
    t1 = np.arange(8, 16, 0.1)
    for i in t1:
        xL.append(np.sin(m.radians(i))*np.cos(m.radians((25/8)*(i-8)+n)))
        yL1.append(np.sin(m.radians(i))*np.sin(m.radians((25/8)*(i-8)+n)))
        yL2.append(-1*np.sin(m.radians(i))*np.sin(m.radians((25/8)*(i-8)+n)))
    return xL, yL1, yL2  
def graph_CLAS():
    plt.ylim(-1, 1)
            
    phis = [25, 35, 85, 95, 145, 155, 205, 215, 265, 275, 325, 335]
    for i in phis:    
        phi = np.radians(i) 
        xpts = [np.sin(np.radians(16))*np.cos(phi), np.sin(np.radians(60))*np.cos(phi)]
        plt.plot(xpts,slope_pts(phi, xpts)[3], color ='purple')
    pvals = np.arange(0, 360, 60)
    for p in pvals:
        plt.plot(conv(p)[0], conv(p)[1], color ='purple')
        plt.plot(conv(p)[0], conv(p)[2], color ='purple')   
    plt.ylim(-0.6, 0.6)
    plt.xlim(-0.6, 0.6)
    plt.xlabel('x (per path length, s = 1m)')
    plt.ylabel('y (per path length, s = 1m)')
    plt.title('Graph of CLAS detector acceptance')
  
def check_MC(phi, theta): #these coordinates are for particles leaving the target before exiting the holding field
    #convert to Cartesian 
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    #I for impact on the detectors, A for passing the aperture 
    I,A = False, False
    #converting to cylindrical
    s = np.sqrt(z**2 + x**2)
    psi = np.arctan2(x,z)
   
    psi_p = psi + 0.3 * l *B *(1/E_p(theta) - 1/E) 
    
    theta_p = np.arccos(s / (m.sqrt(1 + np.tan(psi_p)**2))) 
    
    if(theta_p<m.radians(8) or theta_p>m.radians(35)):
        return False #Exit this function if the particle is out of detection range
    try:
        phi_p = np.sign(y)*np.arccos((1/np.sin(theta_p)) * np.sign(psi_p)*(s / np.sqrt(1 + np.tan(psi_p)**(-2)))) 
    
    except Exception as error:
           #print(error)
           #print(np.degrees(phi), np.degrees(theta_p))
           #If it has an error can we just shimmy it over without it being a problem?
           theta_p += np.radians(0.5)
           phi_p = np.sign(y)*np.arccos((1/np.sin(theta_p)) * np.sign(psi_p)*(s / np.sqrt(1 + np.tan(psi_p)**(-2)))) 
    
    if(abs(y) <= np.sin(m.radians(25)) and abs(m.degrees(psi_p))<65): #Does it go through the aperature
        A = True 
    else: 
        A = False
    x_p = np.sin(theta_p) * np.cos(phi_p)
    y_p = np.sin(theta_p) * np.sin(phi_p)
    z_p = np.cos(theta_p)
   
    if(theta_p<np.radians(16)):
        r = (25/8)*(np.degrees(theta_p)-8) #Pinch around beam dump    
    else: 
        r = 25
    
    dets = [300,0,60,120,180,240]      
    for i in range(3):
        L1 = slope_pts(np.radians(dets[i] + r), 0)[4]
        L2 = slope_pts(np.radians(dets[i] - r), 0)[4]
        if(L1(x_p) > y_p and (L2(x_p) < y_p)):
            I = True
    for i in range(3,6):
        L1 = slope_pts(np.radians(dets[i] + r), 0)[4]
        L2 = slope_pts(np.radians(dets[i] - r), 0)[4]
        if(L1(-1*x_p) > y_p and L2(-1*x_p) < y_p):
            I = True
    if(phi_p <0): #make all phis on (0:2pi), not (-pi, pi) for the next check
        phi_p = 2*np.pi + phi_p
     
    if(not AllSectors and ((phi_p<np.radians(25) and phi_p >=0) or (phi_p > np.radians(335))) ):        
        I = False
 
    if(ShowCLASPlot): #plotting the Monte Carlo
        if(I and A):
            plt.scatter(x_p,y_p, color = hitColor, s = 20)
        if(not I and A): 
           plt.scatter(x_p,y_p, color = missColor, s = 20)
    return (I and A)        

#hitColor = 'green'
#missColor = 'red'


def MC_plot(nT, tmn, tmx, pmn, pmx):  #does an MC plot for debugging
    MakeFancy = True
    phi = 0
    theta = 0
    count = 0
    for i in range(nT):
        phi = np.random.uniform(pmn*10, pmx*10)/10
        theta = np.random.uniform(tmn*10, tmx*10)/10
        if(check_MC(phi, theta)):
            count += csc(theta)*np.sin(theta)*(tmx-tmn)*(pmx-pmn)*L
    if(ShowCLASPlot):
        global hitColor 
        global missColor
        hitColor = 'slateblue'
        missColor = 'palevioletred'
       
        graph_CLAS()
    #    plt.gca().set_aspect('equal')
        plt.scatter([], [], color = hitColor, label = 'Hit detector region')
        plt.scatter([], [], color = missColor, label = 'Missed detector region')
        plt.ylim(-0.5, 0.5)
        plt.legend(loc = 'upper center', bbox_to_anchor = (0.5, -0.15), fancybox = True, shadow = True, ncol = 2 )    
        plt.show()
        
    return count/nT

def bin_MC(nT, tmn, tmx, pmn, pmx): #does the MC plot for adding to file 
    tVals, cVals, ratio= [] ,[], []
    tmn, tmx = int(np.degrees(tmn))-1, int(np.degrees(tmx)+1)
    for theta in range(tmn, tmx):
       phi = 0
       count = 0
       hit = 0
       for j in range(nT):
           phi = np.random.uniform(pmn, pmx)
           
           if(check_MC(phi, np.radians(theta))):
               count += csc(np.radians(theta))*np.sin(np.radians(theta))*m.radians(1)*(pmx-pmn)*Lp    
               hit += 1
       
       cVals.append(count/nT) #these are counts per second not total counts
       tVals.append(theta)
       ratio.append(hit/nT)
    if(ShowEffPlot):
       plt.plot(tVals, ratio, color = 'b')
       plt.xlabel("Angle (beam frame)")
       plt.ylabel("Ratio of detector hits to total simulated e-")
       plt.title("Hit ratio at " + str(E) + " GeV")
       plt.show()
    return tVals, cVals
     
def shift1(phi, theta): #doing the pre and post target shift in one line (how the MC runs)
         x = np.sin(theta) * np.cos(phi)
         y = np.sin(theta) * np.sin(phi)
         z = np.cos(theta)     
         s = np.sqrt(z**2 + x**2) 
         psi = np.arctan2(x,z)
         psi_pp = psi + 0.3*l*B*( (1/E_p(theta)) - (1/E))#beam shift before scattering 
                 
         theta_pp = np.arccos(s/(m.sqrt(1 + np.tan(psi_pp)**2)))  
         phi_pp = np.sign(y)*np.arccos((1/np.sin(theta_pp)) * np.sign(psi_pp)*(s / np.sqrt(1 + np.tan(psi_pp)**(-2)))) 
                   
         return  phi_pp, theta_pp
     
def shift2(phi, theta):#doing the shift in more steps
         x = np.sin(theta) * np.cos(phi)
         y = np.sin(theta)*np.sin(phi)
         z = np.cos(theta)     
         s = np.sqrt(z**2 + x**2) 
         psi = np.arctan2(x,z)
         
         psi_p = psi - 0.3*l*B/E#beam shift before scattering 
         
         theta_p = np.arccos(s/(m.sqrt(1 + np.tan(psi_p)**2)))                
         
         psi_pp = psi + 0.3 * l *B/E_p(theta_p)#beam shift after scattering 
                 
         theta_pp = np.arccos(s/(m.sqrt(1 + np.tan(psi_pp)**2)))                
         phi_pp = np.sign(y)*np.arccos((1/np.sin(theta_pp)) * np.sign(psi_pp)*(s / np.sqrt(1 + np.tan(psi_pp)**(-2)))) 
       
         return phi_pp, theta_pp

def plotShift(): #plots the shift in theta for certain phis
    tVals = np.arange(0, 180, 0.5)
    pVals = np.arange(0, 181, 90)
    plt.clf()
    for phi in pVals:
        #pVals= []
        x,z= 0,0
        tpVals = []
        label = "Phi = " + str(phi)
        for t in range(len(tVals)): 
             x = np.sin(m.radians(tVals[t])) * np.cos(m.radians(phi))
             z = np.cos(m.radians(tVals[t]))
             s = np.sqrt(z**2 + x**2) 
             #s is always one, which makes sense math-wise but feels bad
             psi = np.arctan2(x,z)
             
             psi_p = psi - 0.3*l*B/E#beam shift before scattering 
       #      x_p = np.arcsin(psi_p)
        #     z_p = np.arccos(psi_p)
   
             theta_p = np.arccos(s/(m.sqrt(1 + np.tan(psi_p)**2)))                
             
             psi_pp = psi + 0.3 * l *B/E_p(theta_p)#beam shift after scattering 
             
             theta_pp = np.arccos(s/(m.sqrt(1 + np.tan(psi_pp)**2)))                
            
             tpVals.append(m.degrees(theta_pp))
             
         #    pVals.append( pVals[t] + m.degrees(2*(np.arcsin(0.15/E) -np.arcsin(0.15/(E_p(m.radians(tVals[t])))))))
        plt.plot(tVals, tpVals, label = label)
       
        
    plt.xlabel("Lab theta (angle at target)")
    plt.ylabel("Shifted theta (after leaving holding field)")
    plt.plot(tVals, len(tVals)*[8], '--', color = 'k', label= "Min/max CLAS Range") #CLAS detection bounds
    plt.plot(tVals, len(tVals)*[35], '--', color = 'k')
    plt.title("Theta shift at "+ str(E) + "GeV")
    plt.ylim(5, 38)
    plt.xlim(29, 35)
    plt.plot()
    plt.legend()
    plt.show()

def plot_An(filename1, filename2, amn, amx, rt):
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
    
def plotCR(filename): #Plot count rate from a file 
      tVals, cVals = np.loadtxt(filename, unpack = True) 
      global E
      E = float(int(filename[0:1])+ int(filename[1:2])*0.1)
      
      plt.yscale('log')    
      plt.bar(tVals, cVals)
      plt.xlabel("Angle (beam frame)")
      plt.ylabel("scattering rate(counts/sec*degree)") 
      
      plt.title('Scattering at ' + str(E) + ' GeV')
      plt.show()
    
def plot_AnB(filename1, filename2, amn, amx, rt): 
    #plots count rate with background, comparing with theory plots, 
    #includes statistical uncertanties 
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
    plt.xlim(7, 32.5) #Are we happy with this in the asymmetry from the beam shift
    plt.ylim(amn, amx)
    plt.xlabel('Angle (beam frame)')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV with background' )
    plt.legend()
    plt.show()    

def plot_AnBS(filename1, filename2, amn, amx, rt):
    #plots count rate with background, comparing with theory plots, 
    #includes background and systematic uncertainty 
    plt.clf()   #clear the last p
    ds = 0.001  #Dummy value for systematics
    p_avg = 0.6 # Average polarization
    Nd = 14/3   #Nitrogen dilution factor
    Kf = 0.25   #GeV of backgroudn smearing
    dp = 0.01   #the uncertainty in measurement over the momenta p, in this form it's constant as opposed to doing dp/p in the code
    theta, cent, high, low = np.loadtxt(filename1, unpack = True)
    global E
    E = float(int(filename1[2:3])+ int(filename1[3:4])*0.1)
    tVals, rcVals = np.loadtxt(filename2, unpack = True)
    cVals= rcVals * rt
    dA = []
    for n in range(len(tVals)):
        dA.append( (100/p_avg)*np.sqrt( ds**2 +  (1 + (Nd *2 *dp*E_p(np.radians(tVals[n]))/Kf ) )/cVals[n]) ) 
    '''
    100 -> conversion to percent, 
    ds from assumed systematics
    p_avg -> average polarization factor
    Nd -> nitrogen dilution
    Kf -> background smearing due to Fermi momentum of N 
    cVals -> counts per theta per time
    '''
    print(dA)
    plt.clf()
    plt.plot(theta, cent)
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink', label = 'Theoretical uncertainties')  
    plt.errorbar(tVals, [0]*len(tVals), yerr = dA, fmt = 'o', capsize = 2, label = 'Experimental uncertainties', color = 'orange')
    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(7, 32.5)
    plt.ylim(amn, amx)
    plt.xlabel('Angle (beam frame)')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV with background & systematics' )
    plt.legend()
    plt.show()    
def phiDist(s, N):  #all output as rates with A included
    CLASGaps = [25] #setting the gaps in between sectors including off sectors
    for i in range(1, 7):
        if(i != s):
            CLASGaps.append(i*60-25)
            CLASGaps.append(60*i+25)
    if(s == 0): #for handling sector 0
        CLASGaps.remove(335)
        CLASGaps.remove(25)
        CLASGaps.insert(0, 0)
        CLASGaps.insert(len(CLASGaps)-1,360)   
    CLASGaps = np.radians(CLASGaps)
    
    nBins= 360
    thetas, phis = np.arange(8, 36), np.linspace(0, 360, nBins)
    allHits, hitsMC= [],[]
        
    Res = [],[], []
    #theta, rate by theta bin contents for csc, rate by phi bin contents after acceptance check, list of the accpted phis
    binEdges = np.linspace(0, 2*np.pi, nBins)
    canHit = True
    pRates, pCutRates = np.zeros(nBins), np.zeros(nBins)
    tPhis =[]
    for t in thetas:
        tPhis = []
        theta= np.radians(t)
        pRates = []
        for p in phis:
            phi = np.radians(p)
            canHit = True
    
            for i in range(0, len(CLASGaps)-1, 2):
                if(phi > CLASGaps[i] and phi< CLASGaps[i+1]):
                    canHit = False
            if (not canHit): 
                continue
            if(check_MC(phi, theta)):
                R = rate(theta) * (1 + A*np.cos(phi)) #Remember to change rate if you change bins to be not 1
                pRates = np.append(pRates, R)
                tPhis.append(phi)
#                print('check1')
        if(len(pRates) > 0):
#sending the thetas, rates, reduced rates, and available phis, is good just make sure that they are accurate
            Res[0].append(theta)
            Res[1].append(pRates)
            Res[2].append(tPhis)  
     #       print('check')
        else:
            continue
  #          print("Hmmmm")
    return Res 
    
def dA_byPhi(N, s, rt):
    exp = phiDist(s, N) #theta, rates for csc, rates for MC, accpeted phis at each theta
  #  for i in range(len(exp[0])):
   #     print(np.degrees(exp[0][i]), len(exp[1][i]),len(exp[2][i])  )
    
    thetas, phis = [], []
    guess = 0.1    
    theta = 0
    #pPerT, rRatePerP, cRatePerP, ePerP = np.zeros(len(phis)),np.zeros(len(phis)),np.zeros(len(phis)),np.zeros(len(phis))
    asym = lambda phi, a: rt*rate(theta)*(1+a*np.cos(phi))
    aErrByT, errByP= [], []
    thetas, phis, errByP = exp[0], [], []
    
    for t in range(len(thetas)): 
        errByP, phis = [], exp[2][t]
        theta = thetas[t]
        for p in range(len(phis)):
            errByP.append(np.sqrt(rt * exp[1][t][p] ))
            
      #  print(len(phis), len(exp[1][t]))
        popt, pcov = curve_fit(f = asym, xdata = phis, ydata = np.multiply(rt, exp[1][t]), p0 = guess, sigma = errByP, absolute_sigma= True)
            
        if(ShowPhiPlots and t % 5 == 0):
      
            plt.bar(np.degrees(phis), np.multiply(rt, exp[1][t]), width = np.degrees(phis[1] - phis[0]))
            plt.errorbar(np.degrees(phis), asym(phis, *popt), yerr = errByP, color = 'k')
            plt.xlabel("Phi")
            plt.ylabel("Counts per phi at this theta")
            plt.title("theta = " + str(round(np.degrees(theta))))
            plt.show() #Why are the errs so large!?
            plt.clf()
        #print(popt)
        aErrByT.append(np.sqrt(np.diag(pcov)))
   #     print(pcov)
    plt.clf()
    plt.xlabel("Theta (lab frame)")
    plt.ylabel("dA (percent)")
    plt.title("dA over theta for " + str(int(rt/d)) +" days")
    percentErr = np.multiply(aErrByT , 100)
    #plt.plot(np.degrees(thetas), percentErr, label = str(E) + "GeV")
    #plt.show()
    
    return thetas, percentErr


def PlotPhiAsymm(filename1, filename2, amn, amx):
 
    
    #plots count rate with background, comparing with theory plots, 
    #includes background and systematic uncertainty 
    plt.clf()   #clear the last p
    theta, cent, high, low = np.loadtxt(filename1, unpack = True)
    global E
    E = float(int(filename1[2:3])+ int(filename1[3:4])*0.1)
    tVals, dAs = np.loadtxt(filename2, unpack = True) #radians, percents
    plt.clf()
    plt.plot(theta, cent)
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink', label = 'Theoretical uncertainties')  
    plt.errorbar(np.degrees(tVals), [0]*len(tVals), yerr = dA(tVals, 0.6, dAs/100), fmt = 'o', capsize = 2, label = 'Experimental uncertainties', color = 'orange')
    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(7, 32.5)
    plt.ylim(amn, amx)
    plt.xlabel('Angle (beam frame)')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV from simulated asymmetry fitting' )
    plt.legend()
    plt.show()    

def dA(theta, pol, dStat):
    ds = 0.001  #Dummy value for systematics
    Nd = 14/3   #Nitrogen dilution factor
    Kf = 0.25   #GeV of backgroudn smearing
    dp = 0.01   #the uncertainty in measurement over the momenta p, in this form it's constant as opposed to doing dp/p in the code   
    return (100/pol)*np.sqrt( ds**2 +  (1 + (Nd *2 *dp*E_p(theta)/Kf ) )*dStat**2)     
    #Output in percent
def show_dA(f1, f2, amn, amx, rt, pol, bins):
    #bins has to come in as radians, have a bin edge at the end, and be integers when in degrees
    #go through all of the data files and plot them according to q^2 with the total experimental uncertainites           
  #  files = ["22ByPhiData.txt", "44ByPhiData.txt", "66ByPhiData.txt"]#set of files
    bATots, Qs = [], []
    #get data lists from each file 
    thetas, rates = np.loadtxt(f1, unpack = True)    
    

    thetas = np.radians(thetas)
    for b in bins:  #checking for rounding errors in bin edge matching
        if(b not in thetas):
            print(b)
            
    #bin lists will be formatted as a list of bin edges
    bThetas, bAStats=  [], []
    
    global E 
    E = float(int(f1[0:1])+ int(f1[1:2])*0.1)
    for b in range(len(bins)-1):
        start, stop  =  *np.where(np.round(np.degrees(thetas)) == np.round(np.degrees(bins[b])))[0], *np.where(np.round(np.degrees(thetas)) == np.round(np.degrees(bins[b+1])))[0]        
        bAStat = (np.power( np.sum(np.multiply(rates[start:stop], rt ))       , -1/2))
        bThetas.append(abs(thetas[start] + thetas[stop])/2)
        bAStats.append(bAStat)
        bATots.append(dA(bThetas[b], pol, bAStat))
        Qs.append(Q2(bThetas[b]))
    label6 = 'Experimental uncertainties (6 Sectors)'
    color6 ='orange'
    theta, cent, high, low = np.loadtxt(f2, unpack = True)
    plt.clf()
    plt.plot(theta, cent)
    plt.fill_between(theta, low, high, edgecolor  = 'red', facecolor = 'pink', label = 'Theoretical uncertainties')  

    plt.errorbar(np.degrees(bThetas), [0]*len(bThetas), yerr = bATots , fmt = '.', capsize = 2, label = label6, color = color6)

    plt.plot(theta, [0]*len(theta), '--', color = 'black' )
    plt.xlim(7, 32.5)
    plt.ylim(amn, amx)
    plt.xlabel('Angle (beam frame)')
    plt.ylabel('An(%)')
    plt.title('An at ' + str(E) + ' GeV, ' +str(int(pol * 100) ) + '% pol., '+ str(round(rt/86400)) + ' days' )
    plt.legend()
    plt.show()
       
        #use the total unc function and plot at the various q squared
    

def make_ratio_plots(file5, file6):
    thetas, errs5 = np.loadtxt(file5, unpack = True)    
    errs6 = np.loadtxt(file6, unpack = True)[1]
    ratios = []
    p = float(int(file5[0:1])*1.1)
    
    '''
    for t in range(len(thetas)):
        theta = np.degrees(thetas[t])
        ratios = []
        for i in range(len(rts[0]) ):
            ratios.append(std5[t][i]/std6[t][i] )
    
        label = "theta = " + str(int(theta))
        
        plt.plot(rts[0], len(rts[0])*[1],'--', color = 'k')
        plt.scatter(rts[0], ratios, label = label, s = 10)
        plt.title("Showing the ratio between these two calculations")
        plt.title("Ratio of 5:6 sectors")
        plt.legend()
        plt.xlabel("Days running")
        plt.ylabel("Uncertainty ratio")
        plt.ylim(.5, 1.5)
   #     plt.yscale("log")
        plt.show()
        plt.clf()    
        '''
    plt.scatter(np.degrees(thetas), errs5/errs6)
    plt.plot(np.degrees(thetas), [1] * len(thetas), '--', color = 'k')
    plt.xlabel("theta")
    plt.ylabel("Ratio of 5:6 sector error estimates")
    plt.title("5 vs. 6 sector uncertainity ratio")
    plt.xlim(8.5, 32.5)
 #   plt.ylim(0.999, 1.001)
    plt.show()


#Functions
DoMC         = False  #Make the files with count rates and thetas
DoAnBS       = True  #Plot dA uncertainties with bg and syst
DoCR         = False  #Show the CR plots of the current MC files
CompPhis     = False
PlotShift    = False
showUnc      = False
DoAnBSPhi    = False

#Visualizing
ShowCLASPlot = False
ShowEffPlot  = False
ShowPhiPlots = False
ShowCR       = False 
ShowPhiAsym  = False
hitColor = 'slateblue'
missColor = 'palevioletred'

#Conditions
AllSectors   = True #Defunct, just leave as true
E = 6.6
d = 60*60*24
rt = d*42
A = 0.05 #for simulating the phi distribution data
tmin, tmax, pmin, pmax = np.radians(8), np.radians(33), np.radians(0), np.radians(359)


#debugging controls
warnings.resetwarnings()
#warnings.filterwarnings("error")
#phiDist(-1, 5000) 
#MC_plot(10000, tmin, tmax, pmin, pmax)
#make_ratio_plots("44ByPhiData5S.txt", "44ByPhiData6S.txt"  )
#make_ratio_plots("66ByPhiData5S.txt", "66ByPhiData6S.txt")

if(ShowPhiAsym):
    PlotPhiAsymm("An22.txt","22ByPhiData.txt", -0.5, 0.7)
    PlotPhiAsymm("An44.txt","44ByPhiData.txt", -2, 4)
    PlotPhiAsymm("An66.txt","66ByPhiData.txt", -9,8)

if(showUnc):
    rt = d*40
    #60% 40 days
    bins = [8,9, 10, 11, 12, 13,14, 15,16, 17,20, 23]  
    bins = np.append(bins, 33) #this is here because all binning schemes need the same end 
    bins = np.radians(bins)    
    show_dA("66ByThetaData.txt","An66.txt", -1, 4, rt, 0.6, bins)        
   
    #20% 40 days
    bins = [8, 10,12,14,16]  

    bins = np.append(bins, 33) #this is here because all binning schemes need the same end 
    bins = np.radians(bins)    
    #show_dA("66ByThetaData.txt", "66ByThetaData5S.txt", "An66.txt", -2, 5, rt, 0.2, bins)        
 
    #20% 100 days
    rt = d*100
    bins = [8, 10, 11, 12, 13,14, 15, 17]  
    bins = np.append(bins, 33) #this is here because all binning schemes need the same end 
    bins = np.radians(bins)    
    show_dA("66ByThetaData.txt", "66ByThetaData5S.txt", "An66.txt", -1, 4, rt, 0.2, bins)        
 
    
    
    bins = [8, 9,10, 11, 12, 13,14, 15, 16, 17, 18,20, 22, 25, 27, 29, 31,33]  
 #   bins = np.arange(8, 33)
    rt = d*40 
    bins = np.radians(bins)
    show_dA("44ByThetaData.txt", "44ByThetaData5S.txt", "An44.txt", -4, 4, rt, 0.6, bins)    

    bins = [8, 9,10, 11, 12, 13,14, 15, 16, 17, 18,20, 22, 25, 27, 33]  
#   bins = np.arange(8, 33)
    rt = d*100
    bins = np.radians(bins)
   # show_dA("44ByThetaData.txt", "44ByThetaData5S.txt" ,"An44.txt", -4, 4, rt, 0.2, bins)    
    

if(CompPhis):
    rt = d*42
    
    E = 2.2
    ptData, ptErrs = dA_byPhi(5000, -1, rt) #number of events generates per phi per theta, which sector is off, runtime
    f1 = open("22ByPhiData6S.txt", "w")
    np.savetxt(f1, np.c_[ptData, ptErrs])
    f1.close()
    
    E = 4.4
    ptData, ptErrs = dA_byPhi(5000, -1, rt) #number of events generates per phi per theta, which sector is off, runtime
    f2 = open("44ByPhiData6S.txt", "w")
    np.savetxt(f2, np.c_[ptData, ptErrs])
    f2.close()
    E = 6.6
    ptData, ptErrs = dA_byPhi(5000, -1, rt) #number of events generates per phi per theta, which sector is off, runtime
    f3 = open("66ByPhiData6S.txt", "w")
    np.savetxt(f3, np.c_[ptData, ptErrs])
    f3.close()
    E = 2.2
    ptData, ptErrs = dA_byPhi(5000, 0, rt) #number of events generates per phi per theta, which sector is off, runtime
    f4 = open("22ByPhiData5S.txt", "w")
    np.savetxt(f4, np.c_[ptData, ptErrs])
    f4.close()
    
    E = 4.4
    ptData, ptErrs = dA_byPhi(5000, 0, rt) #number of events generates per phi per theta, which sector is off, runtime
    f5 = open("44ByPhiData5S.txt", "w")
    np.savetxt(f5, np.c_[ptData, ptErrs])
    f5.close()
    E = 6.6
    ptData, ptErrs = dA_byPhi(5000, 0, rt) #number of events generates per phi per theta, which sector is off, runtime
    f6 = open("66ByPhiData5S.txt", "w")
    np.savetxt(f6, np.c_[ptData, ptErrs])
    f6.close()
    5
if(PlotShift):
   # E = 2.2
   # plotShift()
    E = 4.4
    plotShift()
    E = 6.6
    plotShift()
    
if(DoMC):
    N = 10000
    '''
    E = 2.2
    tData2, cData2 = bin_MC(N, tmin,tmax, pmin, pmax)
    f2 = open('22ByThetaData5S.txt', 'w')
    np.savetxt(f2, np.c_[tData2, cData2])
    f2.close()
    E = 4.4
    tData4, cData4 = bin_MC(N, tmin,tmax, pmin, pmax)
    f4 = open('44ByThetaData5S.txt', 'w')
    np.savetxt(f4, np.c_[tData4, cData4])
    f4.close()
    '''
    E = 6.6
    tData6, cData6 = bin_MC(N, tmin,tmax, pmin, pmax)
    f6 = open('66ByThetaData5S.txt', 'w')
    np.savetxt(f6, np.c_[tData6, cData6])
    f6.close()
if(DoCR):
    plotCR("22Data.txt")
    plotCR("44Data.txt")
    plotCR("66Data.txt")
    
if(DoAnBSPhi):
    plot_AnBS("An22.txt","22ByPhiData.txt", -0.5, 0.7, rt)
    plot_AnBS("An44.txt","44ByPhiData.txt", -2, 4, rt)
    plot_AnBS("An66.txt","66ByPhiData.txt", -9, 8, rt)


if(DoAnBS):
    plot_AnBS("An22.txt","22Data.txt", -0.5, 0.7, rt)
    plot_AnBS("An44.txt","44Data.txt", -2, 4, rt)
    plot_AnBS("An66.txt","66Data.txt", -9, 8, rt)
