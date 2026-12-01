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
    experimental_data = 'pth_pkl_file'
    path_for_best_karhu = 'karhu_model.pt'
    path_for_best_eq_model = 'eq_model.pt'
    dataset_path = 'dataset_path'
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
    #bounds = torch.tensor([[0.04, 0.15], [0.2, 1.2]])
    bounds = torch.tensor([[0.5, 8.0], [0.2, 1.2]])
    
    ninitial = 10
    
    for key in data1.keys():
        try:
            fid = open(key+'/resultdictionary_den.pkl', 'rb')
            data2 = pkl.load(fid)
            # Good samples exist already 
            y_vals = data2['y']
            x_vals = data2['x']
            idx = torch.argmax(y_vals)
            x = x_vals[idx,:]
            #if torch.max(data2['y']) > - 200:
            if float(torch.abs(x[0] - 2.0)) > 1e-4 :
                if float(torch.abs(x[0] - 6.0)) >1e-4:  
                    if float(torch.abs(x[0] - 1.0)) >1e-4:  
                        print('Skipping: ', key)
                        continue 
        except:
            print('Proceeding')    
        os.makedirs(key, exist_ok=True)
        casedict = data1[key]
        def optimization_function(x):
            wconst = x[0]
            stability_fraction = x[1]
#            slope_c = x[2]
#           slope_exp1 =x[3]
#            slope_exp2 = x[4]
            slope_c = torch.tensor(2000)
            #slope_c = torch.tensor(0)
            slope_exp1 = torch.tensor(1.0)
            slope_exp2 = torch.tensor(1.0)
            
            outputdict = run_eped_analysis(casedict, eq_model, karhu_model, dataset, wconst=wconst, 
                                                                           stability_fraction=stability_fraction, slope_c=slope_c, slope_exp1=slope_exp1, 
                                                                           slope_exp2=slope_exp2, dengrad=2)
            summary = -torch.sum(torch.abs(outputdict['te_target'] - outputdict['te_pred']))
            return summary
        #initial = torch.rand(ninitial,5)*(bounds[:,1] - bounds[:,0]) + bounds[:,0]
        initial =  torch.rand(ninitial,2)*(bounds[:,1] - bounds[:,0]) + bounds[:,0]
        y_in = torch.zeros(ninitial)
        #results = []
        #with Pool(processes=6) as pool:
        for i in range(ninitial):
            y_in[i] = optimization_function(initial[i,:])
        y_vals1 = y_in.to(torch.float64).unsqueeze(0)
        x_vals1 = initial.to(torch.float64)
        x_vals = torch.cat((x_vals, x_vals1))
        y_vals = torch.cat((y_vals.T, y_vals1.T))
        y_vals = y_vals.T   
        for i in tqdm.tqdm(range(10)):
#            gp = SingleTaskGP(train_X = x_vals, train_Y=y_vals.T, input_transform=Normalize(d=5))
            gp = SingleTaskGP(train_X = x_vals, train_Y=y_vals.T, input_transform=Normalize(d=2))
            mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
            fit_gpytorch_mll(mll)
            logEI = qLogExpectedImprovement(model=gp, best_f=y_in.max())
            bounds_norm = torch.stack([torch.zeros(5), torch.ones(5)]).to(torch.float64)
            candidates, acq_value = optimize_acqf(
                logEI, bounds=bounds.T, q=2, num_restarts=20, raw_samples=40,
                )
            for candidate in candidates:
                new_y = optimization_function(candidate)
                x_vals = torch.cat((x_vals, candidate.unsqueeze(0)))
                y_vals = torch.cat((y_vals.T, new_y.unsqueeze(0).unsqueeze(0)))
                y_vals = y_vals.T
            candidates = torch.rand(3,2)*(bounds[:,1] - bounds[:,0]) + bounds[:,0]
            for cadidate in candidates:
                new_y = optimization_function(candidate)
                x_vals = torch.cat((x_vals, candidate.unsqueeze(0)))
                y_vals = torch.cat((y_vals.T, new_y.unsqueeze(0).unsqueeze(0)))
                y_vals = y_vals.T            
        idx = torch.argmax(y_vals)
        x = x_vals[idx,:]
        print(x, y_vals[:,idx])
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
                                                                           slope_exp2=slope_exp2, dengrad=2)
    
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
        xgrid = torch.linspace(2.0, 6.0,100)
        ygrid =torch.linspace(0.2, 1.2, 100)
    ##xgrid = torch.linspace(-1, 1.0,100)
    ##ygrid =torch.linspace(-1, 1.0, 100)
    #triang = tri.Triangulation(xs[:,0], xs[:,1])
    #interpolator = tri.LinearTriInterpolator(triang, ys)
        Xi, Yi = torch.meshgrid(xgrid, ygrid)
        #x_in = torch.cat((Xi.reshape(10000,1), Yi.reshape(10000,1)),axis=1)
        resultdict = {'x': x_vals, 'y':y_vals}
        fid = open(key+'/resultdictionary_den.pkl', 'wb')
        pkl.dump(resultdict, fid)
        fid.close()
        gp = SingleTaskGP(train_X = x_vals, train_Y=y_vals.T, input_transform=Normalize(d=2))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        Zi = torch.zeros(100, 100)
        for ii in range(100):
            for jj in range(100):
                Zi[jj,ii] = gp.posterior(torch.tensor([Xi[ii,jj], Yi[ii,jj]]).unsqueeze(0)).mean
        plt.figure(1)
        plt.contourf(xgrid.detach().numpy(), ygrid.detach().numpy(), Zi.detach().numpy(), levels=14, cmap='jet')
        plt.gca().set_aspect(4.0/1.0)
        plt.xlabel('Ballooning critical pedestal multiplier')
        plt.ylabel('Fraction of ideal MHD boundary')
        plt.savefig(key+'/contourf'+'_best_fit_den_'+str(torch.max(y_vals))+'.svg')
        plt.close()
    
           
        

