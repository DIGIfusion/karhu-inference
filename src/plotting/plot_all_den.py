import torch
import matplotlib.pyplot as plt
import pickle as pkl


if  __name__ == '__main__':
    experimental_data = '/dataset/project_2020669/JET_pdb/utils/lorenzo_fits.pkl'
    
    x0 = torch.linspace(0.9, 1.0, 64)  
    fid1 = open(experimental_data, 'rb')
    data1 = pkl.load(fid1)
    bounds = torch.tensor([[0.04, 0.15], [0.2, 1.2]])
    
    ninitial = 300
    
    wcs = []
    stb = []
    
    for key in data1.keys():
        fid = open(key+'/resultdictionary_den.pkl', 'rb')
        data2 = pkl.load(fid)
        fid.close()
        casedict = data1[key]
        x_vals = data2['x']
        y_vals = data2['y']
        idx = torch.argmax(y_vals)
        x = x_vals[idx,:]
        y = y_vals[0][idx]
        wcs.append(x[0])
        stb.append(y)
    plt.plot(stb, wcs, 'bo', markersize=10)
    plt.ylim(1.0, 8.0)
    # plt.xlim(0.2, 1.2)
    # plt.plot(0.076, 1.0, 'ko', markersize=20)
    # plt.gca().set_aspect(1.0/7.0)
    plt.ylabel('Transport constraint multiplier')
    plt.xlabel('fit quality')
    # plt.xlabel('Fraction of ideal MHD boundary')
    plt.savefig('wconst_rad_den_fitquality.svg')
    plt.close()
        
    
           
        

