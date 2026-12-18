import torch
# from karhu_training.models import GMaxPredictor, eqPredictor, setup_dataset_eq
import matplotlib.pyplot as plt
# from eped_tools import run_eped_profile, run_eped_analysis
import pickle as pkl
# from botorch.models import SingleTaskGP
# from botorch.models.transforms import Normalize
# from botorch.fit import fit_gpytorch_mll
# from gpytorch.mlls import ExactMarginalLogLikelihood
# from botorch.acquisition import qLogExpectedImprovement
# from botorch.optim import optimize_acqf
# from multiprocessing import Pool
# import tqdm
# import numpy as np
# import matplotlib.tri as tri
# import os


if  __name__ == '__main__':
    experimental_data = '/dataset/project_2020669/JET_pdb/utils/lorenzo_fits.pkl'
    # path_for_best_karhu = '/scratch/project_462001429/KARHU/karhu-training/models/model_KARHU_feedforward_best/model.pt'
    # path_for_best_eq_model = '/scratch/project_462001429/KARHU/karhu-training/models/model_equilibrium_model_trained_with_best_karhu/model.pt'
    # dataset_path = '/scratch/project_462001429/KARHU/training_db_grid3/'
    # eq_model_config = {
    #     "conv_input_sizes": (64, 64, 64, 128),
    #     "scalar_inputs": 5,
    #     "conv_kernel_sizes": (7, 5, 3),
    #     "out_channels": 16,
    #     "pool_kernel_size": 2,
    #     "fc_hidden_dims": 128,
    #     "conv_dropout": 0.0,
    #     "fc_dropout": 0.0,
    # }
    # karhu_config = {
    #     "conv_input_sizes": (64, 64, 64, 128),
    #     "scalar_inputs": 3,
    #     "conv_kernel_sizes": (7, 5, 3),
    #     "out_channels": 32,
    #     "pool_kernel_size": 2,
    #     "fc_hidden_dims": (256, 128),
    #     "conv_dropout": 0.0,
    #     "fc_dropout": 0.0,
    # }
    # eq_model = eqPredictor(eq_model_config)
    # eq_model.load_state_dict(torch.load(path_for_best_eq_model))
    # karhu_model = GMaxPredictor(karhu_config)
    # karhu_model.load_state_dict(torch.load(path_for_best_karhu))
    # dataset, data_config = setup_dataset_eq(dir_path=dataset_path, multiple=True)
    
    x0 = torch.linspace(0.9, 1.0, 64)  
    fid1 = open(experimental_data, 'rb')
    data1 = pkl.load(fid1)
    # bounds = torch.tensor([[0.04, 0.15], [1.0, 1.2], [1.0, 10000.0], [1.0, 1.5], [1.0, 1.5]])
    bounds = torch.tensor([[0.04, 0.15], [0.2, 1.2]])
    
    ninitial = 300
    
    wcs = []
    stb = []
    
    for key in data1.keys():
    #keys = ['96922_T006', '96197_T010']
    #for key in keys:           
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
#    plt.xlim(0.2, 1.2)
    #plt.plot(0.076, 1.0, 'ko', markersize=20)
#    plt.gca().set_aspect(1.0/7.0)
    plt.ylabel('Transport constraint multiplier')
    plt.xlabel('fit quality')
    #plt.xlabel('Fraction of ideal MHD boundary')
    plt.savefig('wconst_rad_den_fitquality.svg')
    plt.close()
        
    
           
        

