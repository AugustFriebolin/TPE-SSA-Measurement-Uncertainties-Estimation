import matplotlib.pyplot as plt
import numpy as np
#from brokenaxes import brokenaxes

E = 6.6
mp = 0.938
if(E == 4.4):
    eps, Q2s, ts, AnGs, AnRg = np.loadtxt("An_4.txt", unpack = True)
    thetas, mid, low, high = np.loadtxt("An44.txt", unpack = True)
    title = "Partonic vs. hadronic calculations at " + str(E) + " GeV"
if(E == 6.6):
    eps, Q2s, ts, AnGs, AnRg = np.loadtxt("An_6.txt", unpack = True)
    thetas, mid, low, high = np.loadtxt("An66.txt", unpack = True)
    title = "Partonic vs. hadronic calculations at " + str(E) + " GeV"
    
pQs = []
for i in range(len(AnGs)):
    AnGs[i] = AnGs[i]*100
for i in range(len(thetas)):
    pQs.append(E*E*2*mp*(1-np.cos(np.radians(thetas[i])))/(mp+E*(1-np.cos(np.radians(thetas[i])))) )

mts = np.arange(8, 32, 1)

urs = []
for i in mts:
    urs.append(E*E*2*mp*(1-np.cos(np.radians(i)))/(mp+E*(1-np.cos(np.radians(i))) ))
plt.plot(Q2s, AnGs, label = "partonic calculation (Afanasev, 2005)", color = 'green')
plt.plot(urs, np.zeros(len(urs)), '--', color = 'black', label = 'Q^2 covered in this experiment')

plt.plot(pQs, mid, label ="hadronic calculation (Blunden, 2023)", color = "blue")

plt.fill_between(pQs, low, high, edgecolor  = 'red', facecolor = 'pink')  
plt.xlabel('Q^2 (GeV^2)')
plt.ylabel('An (%)')
plt.title(title)
plt.legend(loc = 'lower center', bbox_to_anchor=(0.5, -0.35),
          fancybox=True, shadow=True, ncol=2)
plt.xlim(0, 5)
plt.ylim(-0.5, 4)
plt.show()