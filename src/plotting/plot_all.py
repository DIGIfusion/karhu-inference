import torch
import matplotlib.pyplot as plt
import pickle as pkl


if __name__ == '__main__':
    experimental_data = '/dataset/project_2020669/JET_pdb/utils/lorenzo_fits.pkl'
    fid1 = open(experimental_data, 'rb')
    data1 = pkl.load(fid1)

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
        x = x_vals[idx, :]
        wcs.append(x[0])
        stb.append(x[1])
    
    print(x_vals)
    print(y_vals)

    plt.plot(stb, wcs, 'bo', markersize=10)
    # plt.ylim(0.04, 0.15)
    plt.xlim(0.2, 1.2)
    plt.plot(0.076, 1.0, 'ko', markersize=20)
    # plt.gca().set_aspect(1.0/0.11)
    plt.ylabel('Ballooning critical pedestal multiplier')
    plt.xlabel('Fraction of ideal MHD boundary')
    plt.savefig('wconst_rad.svg')
    plt.close()
