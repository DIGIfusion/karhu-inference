import torch
from karhu_training.models import GMaxPredictor, eqPredictor, setup_dataset_eq
import matplotlib.pyplot as plt
from eped_tools import run_eped_profile, run_eped_analysis
import pickle as pkl
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf
from multiprocessing import Pool
import tqdm
import numpy as np
import matplotlib.tri as tri
import os





if  __name__ == '__main__':
    experimental_data = '/dataset/project_2020669/JET_pdb/utils/lorenzo_fits.pkl'
    path_for_best_karhu = '/scratch/project_462001429/KARHU/karhu-training/models/model_KARHU_feedforward_best/model.pt'
    path_for_best_eq_model = '/scratch/project_462001429/KARHU/karhu-training/models/model_equilibrium_model_trained_with_best_karhu/model.pt'
    dataset_path = '/scratch/project_462001429/KARHU/training_db_grid3/'
    eq_model_config = {
        "conv_input_sizes": (64, 64, 64, 128),
        "scalar_inputs": 5,
        "conv_kernel_sizes": (7, 5, 3),
        "out_channels": 16,
        "pool_kernel_size": 2,
        "fc_hidden_dims": 128,
        "conv_dropout": 0.0,
        "fc_dropout": 0.0,
    }
    karhu_config = {
        "conv_input_sizes": (64, 64, 64, 128),
        "scalar_inputs": 3,
        "conv_kernel_sizes": (7, 5, 3),
        "out_channels": 32,
        "pool_kernel_size": 2,
        "fc_hidden_dims": (256, 128),
        "conv_dropout": 0.0,
        "fc_dropout": 0.0,
    }
    eq_model = eqPredictor(eq_model_config)
    eq_model.load_state_dict(torch.load(path_for_best_eq_model))
    karhu_model = GMaxPredictor(karhu_config)
    karhu_model.load_state_dict(torch.load(path_for_best_karhu))
    dataset, data_config = setup_dataset_eq(dir_path=dataset_path, multiple=True)
    
    x0 = torch.linspace(0.9, 1.0, 64)  
    fid1 = open(experimental_data, 'rb')
    data1 = pkl.load(fid1)
    #bounds = torch.tensor([[0.04, 0.15], [1.0, 1.2], [1.0, 10000.0], [1.0, 1.5], [1.0, 1.5]])
    bounds = torch.tensor([[0.04, 0.15], [0.2, 1.2]])
    
    ninitial = 300
    
    #for key in data1.keys():
    keys = ['96922_T006', '96197_T010']
    for key in keys:           
        fid = open(key+'/resultdictionary.pkl', 'rb')
        data2 = pkl.load(fid)
        fid.close()
        casedict = data1[key]
        x_vals = data2['x']
        y_vals = data2['y']
        idx = torch.argmax(y_vals)
        x = x_vals[idx,:]
        wconst = x[0]
        stability_fraction = x[1]
        #slope_c = x[2]
        #slope_exp1 =x[3]
        #slope_exp2 = x[4]
        slope_c = torch.tensor(2000)
        #slope_c = torch.tensor(0)
        slope_exp1 = torch.tensor(1.0)
        slope_exp2 = torch.tensor(1.0)
        outputdict = run_eped_analysis(casedict, eq_model, karhu_model, dataset, wconst=wconst, 
                                                                           stability_fraction=stability_fraction, slope_c=slope_c, slope_exp1=slope_exp1, 
                                                                           slope_exp2=slope_exp2)
    
        plt.figure(1)
        plt.plot(x0, outputdict['te_target'],'k')
        plt.plot(x0, outputdict['te_pred'],'r')
        plt.plot(x0, outputdict['te_ins'],'r--')
        plt.xlabel('$\Psi_n$')
        plt.ylabel('$T_e$ (eV)')
        ymax = int(torch.max(outputdict['te_ins']))
        ymax1 = int(torch.max(outputdict['te_pred']))
        ymax = max(ymax, ymax1)
        plt.ylim(0, ymax)
        plt.xlim(0.9, 1.0)
        plt.gca().set_aspect(0.1/ymax)
        plt.savefig(key+'/profile_comparison_'+str(wconst)+'_'+str(stability_fraction)+'.svg')
        plt.close()
    #xs = np.array(x_vals)
    #ys = np.array(y_vals.squeeze())
        xgrid = torch.linspace(0.04, 0.15,100)
        ygrid =torch.linspace(0.2, 1.2, 100)
    ##xgrid = torch.linspace(-1, 1.0,100)
    ##ygrid =torch.linspace(-1, 1.0, 100)
    #triang = tri.Triangulation(xs[:,0], xs[:,1])
    #interpolator = tri.LinearTriInterpolator(triang, ys)
        Xi, Yi = torch.meshgrid(xgrid, ygrid)
        #x_in = torch.cat((Xi.reshape(10000,1), Yi.reshape(10000,1)),axis=1)
        gp = SingleTaskGP(train_X = x_vals, train_Y=y_vals.T, input_transform=Normalize(d=2))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        Zi = torch.zeros(100, 100)
        for ii in range(100):
            for jj in range(100):
                Zi[jj,ii] = gp.posterior(torch.tensor([Xi[ii,jj], Yi[ii,jj]]).unsqueeze(0)).mean
        plt.figure(1)
        plt.contourf(xgrid.detach().numpy(), ygrid.detach().numpy(), Zi.detach().numpy(), levels=14, cmap='jet')
        plt.plot(0.076, 1.0, 'ko', markersize=20)
        plt.gca().set_aspect(0.11/1.0)
        plt.xlabel('Ballooning critical pedestal multiplier')
        plt.ylabel('Fraction of ideal MHD boundary')
        plt.savefig(key+'/contourf'+'_best_fit_'+str(torch.max(y_vals))+'.svg')
        plt.close()
        
    
           
        

