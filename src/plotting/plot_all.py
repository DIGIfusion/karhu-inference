import torch
import matplotlib.pyplot as plt
import pickle as pkl

# ---- publication style ----
plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 0.8,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "xtick.minor.visible": True,
    "ytick.minor.visible": True,
    "legend.frameon": False,
    "savefig.dpi": 300,
})


if __name__ == '__main__':
    experimental_data = '/dataset/project_2020669/JET_pdb/utils/lorenzo_fits.pkl'
    fid1 = open(experimental_data, 'rb')
    data1 = pkl.load(fid1)

    wcs = []
    stb = []

    for key in data1.keys():       
        fid = open("data/" +key+'/resultdictionary_den.pkl', 'rb')
        data2 = pkl.load(fid)
        fid.close()
        casedict = data1[key]
        x_vals = data2['x']
        y_vals = data2['y']
        idx = torch.argmax(y_vals)
        x = x_vals[idx, :]
        wcs.append(x[0])
        stb.append(x[1])

    fig, ax = plt.subplots(1, 1, figsize=(6, 5))
    plt.plot(stb, wcs, 'bo', markersize=6, label="Best fit per JET case")
    plt.ylim(0.04, 0.16)
    plt.xlim(0.75, 1.25)
    plt.plot(1.0, 0.076, 'kx', markersize=12, label="C=0.076, exactly on ideal MHD boundary")
    # plt.gca().set_aspect(1.0/0.11)
    plt.grid(True)
    plt.ylabel('Ballooning critical pedestal multiplier')
    plt.xlabel('Fraction of ideal MHD boundary')
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18))
    plt.savefig('wconst_rad.png', bbox_inches='tight')
    plt.savefig('wconst_rad.pdf', bbox_inches='tight')
    plt.close()
