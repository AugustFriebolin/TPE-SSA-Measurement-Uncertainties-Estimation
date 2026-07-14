import matplotlib.pyplot as plt
import numpy as np 
import math as m
def reader(filename):
    p1, t1 = np.loadtxt(filename, unpack = True)
    x, y= [], []
    x.append(np.sin(np.radians(t1)) * np.cos(np.radians(p1)))
    y.append(np.sin(np.radians(t1)) * np.sin(np.radians(p1)))
    plt.scatter(x,y,color = 'g')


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

def check_MC(phi, theta):
    x = np.sin(m.radians(theta)) * np.cos(m.radians(phi))
    y = np.sin(m.radians(theta)) * np.sin(m.radians(phi))
    z = np.cos(m.radians(theta))
    I,A = False, False
    s = np.sqrt(z**2 + x**2) 
    
    psi_p = np.arctan2(x,z)  #  + holding field rotation
    
    theta_p = np.arccos(s / (m.sqrt(1 + np.tan(psi_p)**2)))
    phi_p = np.sign(y)*np.arccos((1/np.sin(theta_p)) * np.sign(psi_p)*(s / np.sqrt(1 + np.tan(psi_p)**(-2)))) 
    x_p = np.sin(m.radians(theta_p)) * np.cos(m.radians(phi_p))
    y_p = np.sin(m.radians(theta_p)) * np.sin(m.radians(phi_p))
    z_p = np.cos(m.radians(theta_p))

    psi_pp = psi_p
    #np.arctan2(x,z) + 2*(np.arcsin(0.15/(E)) -np.arcsin(0.15/(E_p(m.radians(theta))))) # + beam field affect, skipping prime in favor of prime prime for the rest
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
    P= False
    P= I and A
    if(False): #plotting the Monte Carlo
        if(P):
            plt.plot(x_pp, y_pp,'go', color = 'green')
        else: 
            plt.plot(x_pp,y_pp,'go', color = 'red')
    return (P)        

def make_cut_set():
    f = open("LessPhiPts.txt", 'w')
    
    for t in range(1, 35,3):
        for p in range(0,155, 1):
            if check_MC(p, t):
                f.write(str(p) + ' ' + str(t) + '\n')
        for p in range(206,360, 1):
            if check_MC(p, t):
                f.write(str(p) + ' ' + str(t) + '\n')
            
    plt.show()
    f.close()


def make_full_set():
    f = open("FullPhiPts.txt", 'w')
    
    for t in range(1, 35,3):
        for p in range(0,360, 1):
            if check_MC(p, t):
                f.write(str(p) + ' ' + str(t) + '\n')
            
    plt.show()
    f.close()


plt.clf()
#make_cut_set()
#make_full_set()
reader('FullPhiPts.txt')