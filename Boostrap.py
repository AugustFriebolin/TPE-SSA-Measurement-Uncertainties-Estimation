import numpy as np
from numpy import random
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


E = 6.6  #GeV
L = 10**(34) #e/s*cm^2
Lp = L*3/17
m_p = 0.938 #MeV -> GeV
alpha = 1/137
xVals = np.arange(1, 179, 0.1)
mu_p = 2.79
B = 5 *6.6/11  #T, 5 is the default when running at 11 GeV, 
l = 0.2 #m, radius of the magnetic field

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
    return m_csc(theta)*((1+Tau(theta))**(-1))*(GE(theta)**2 + (Tau(theta)/ep(theta))*GM(theta)**2)
def rate(theta): #this has to have inputs from iterations over integer theta and phi
    return csc(theta)*np.radians(1)*np.radians(3) * Lp *np.sin(theta) #changed to dTheta = 3 because of how this is plotted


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
        xL.append(np.sin(np.radians(i))*np.cos(np.radians((25/8)*(i-8)+n)))
        yL1.append(np.sin(np.radians(i))*np.sin(np.radians((25/8)*(i-8)+n)))
        yL2.append(-1*np.sin(np.radians(i))*np.sin(np.radians((25/8)*(i-8)+n)))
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
    
    theta_p = np.arccos(s / (np.sqrt(1 + np.tan(psi_p)**2))) 
    
    if(theta_p<np.radians(8) or theta_p>np.radians(35)):
        return False #Exit this function if the particle is out of detection range
    try:
        phi_p = np.sign(y)*np.arccos((1/np.sin(theta_p)) * np.sign(psi_p)*(s / np.sqrt(1 + np.tan(psi_p)**(-2)))) 
    
    except Exception as error:
           #print(error)
           #print(np.degrees(phi), np.degrees(theta_p))
           #If it has an error can we just shimmy it over without it being a problem?
           theta_p += np.radians(0.5)
           phi_p = np.sign(y)*np.arccos((1/np.sin(theta_p)) * np.sign(psi_p)*(s / np.sqrt(1 + np.tan(psi_p)**(-2)))) 
    
    if(abs(y) <= np.sin(np.radians(25)) and abs(np.degrees(psi_p))<65): #Does it go through the aperature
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
            plt.plot(x_p,y_p,'o', color = 'green')
        if(not I and A): 
            plt.plot(x_p,y_p,'o', color = 'red')
    return (I and A)        

def make_set(filename):
    f = open(filename, 'w')
    for t in range(tMin, tMax, 3):
        for p in range(0,360):
            if check_MC(np.radians(p), np.radians(t)):
                f.write(str(t) + ' ' + str(p) + '\n')
    plt.show()
    f.close()

def getA(t, rt): #Make a set of rates from the generated experiment
    guess = 0.001
    tPhis = []
    cnts = []
    phi =0
    A= 0.01
    cnts, tPhis = [], [] #counts and associated phi values for this theta
    for p in range(0,360):
        phi  = np.radians(p)
      
        if(check_MC( phi, t)):

            l  = (1 + A * np.cos(phi)) * rate(t) * rt
            cnts.append(random.poisson(l))
            tPhis.append(phi)
    
    func = lambda p2, A2:  np.array([(1+A2*np.cos(p2))*rate(t) * rt]).flatten()   
#    try:
    popt, pcov = curve_fit(func, tPhis, cnts, p0 = guess)

    return popt

def get_dA(file): #plots the asymmetry uncertainty for the accepted coordinate file over a ~100 days
    tmin = 8
    tmax = 33
    plt.clf()
    thetas, tRuntimes, tStds = [], [],[]
    for t in range(tmin, tmax, 5):
        A_std = []
        ensemble_size = 25 #number of experiments simulated per runtime
        rts=[] #run times in days
        
        for rt in range(d, d*100, d*5):
            As = []
            rts.append(rt/d) 
            for e in range(ensemble_size):
                A = getA(np.radians(t), rt)
        #        print(A)
                As.append(A)
         
            A_std.append(np.std(As))
        thetas.append(np.radians(t))
        tRuntimes.append( rts)
        tStds.append( A_std)
    return thetas, tRuntimes, tStds
    
def make_plots(file ):
    runtimes, A_stds = np.loadfile(file)
    plt.plot(runtimes, A_stds, label = ' Theta = ' + str(t))
    plt.yscale('log')        
    plt.xlabel("Days")
    plt.ylabel("Standard deviation in A_n")
    if file == 'FullPhiPts.txt':
        plt.title('Full phi range at ' + str(E) + " GeV")
    else:
        plt.title('Partial phi range at '  + str(E) + " GeV")
        plt.legend(loc = 'upper center', bbox_to_anchor = (1.15, 0.75), fancybox = True, shadow = True, ncol = 1 )    
        
    plt.show()  
    plt.clf()
def make_ratio_plots(file5, file6):
    import ast
    #thetas, rts, std5= np.loadtxt(file5, unpack = True)
    data= np.loadtxt(file5, dtype=str, delimiter="\t")
    
    thetas = data[:,0].astype(float)
    rts = [ast.literal_eval(item) for item in data[:,1]]
    std5 = [ast.literal_eval(item) for item in data[:,2]]
    
    data6= np.loadtxt(file6, dtype=str, delimiter="\t")
    

    std6 = [ast.literal_eval(item) for item in data6[:,2]]
    ratios = []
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
MakeData = False
TimeBootStrap = False

AllSectors = True
ShowCLASPlot = False 
tMin = 10
tMax = 32
d = 86400


make_ratio_plots("5SectorBootstrap.txt", "6SectorBootstrap.txt")

if(MakeData):
    '''
    ts, ss, das = get_dA("LessPhiPts.txt")
    rows = []
    for i in range(len(ts)): 
        float_val = f"{ts[i]:.2f}"
        list1_str = "[" + ", ".join(f"{x:.2f}" for x in ss[i]) + "]"
        list2_str = "[" + ", ".join(f"{x:.10f}" for x in das[i]) + "]"
        rows.append([float_val, list1_str, list2_str])

    f1 = open("5SectorBootstrap.txt", "w")
    np.savetxt(f1, rows, fmt="%s", delimiter="\t")  
    f1.close()
    '''
    ts, ss, das = get_dA("FullPhiPts.txt")
    
    
    rows = []
    for i in range(len(ts)): 
        float_val = f"{ts[i]:.2f}"
        list1_str = "[" + ", ".join(f"{x:.2f}" for x in ss[i]) + "]"
        list2_str = "[" + ", ".join(f"{x:.10f}" for x in das[i]) + "]"
        rows.append([float_val, list1_str, list2_str])

    f2 = open("6SectorBootstrap.txt", "w")
    np.savetxt(f2, rows, fmt="%s", delimiter="\t")  
    f2.close()
    
if MakeData: #Defunct
    AllSectors = True
    make_set('FullPhiPts.txt')
    AllSectors = False
    make_set('LessPhiPts.txt')
    
if (TimeBootStrap):
    AllSectors = True
    plots('FullPhiPts.txt') #with all 6 sectors 
    AllSector = False
    plots('LessPhiPts.txt') #with the left sector turned off 
#get_dA('LessPhiPts.txt', 13, 100000)