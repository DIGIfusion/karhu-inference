import torch
from karhu_training.models import GMaxPredictor, eqPredictor, setup_dataset_eq
import matplotlib.pyplot as plt
from eped_tools import run_eped_profile, run_eped_analysis
import pickle as pkl


if  __name__ == '__main__':
    experimental_data = '/dataset/project_2020669/JET_pdb/utils/lorenzo_fits.pkl'
    
    x0 = torch.linspace(0.9, 1.0, 64)  
    fid1 = open(experimental_data, 'rb')
    data1 = pkl.load(fid1)
    bounds = torch.tensor([[0.04, 0.15], [0.5, 1.5], [0.0, 20.0], [0.0, 4.0], [0.0, 4.0]])
    
    ninitial = 20
    for key in ['96922_T006']:
        casedict = data1[key]
        fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 10))
        ax[0].plot(casedict['psi']+0.063, casedict['nes'],'k')
        ax[0].set_xlim(0.9, 1.0)
        ax[0].set_ylim(0, 5)
        ax[0].set_aspect(0.1/5)
        ax[0].set_ylabel('$n_e$ ($10^{19}$ m$^{-3}$)')
        ax[1].plot(casedict['psi']+0.063, 1e3*casedict['tes'],'k')
        ax[1].set_aspect(0.1/1000)
        ax[1].set_ylim(0, 1000)
        ax[1].set_xlim(0.9,1.0)
        ax[1].set_ylabel('$T_e$ (eV)')
        ax[1].set_xlabel('$\Psi_n$')
        plt.savefig('test.svg')
        plt.close()
        #def optimization_function(x):
          #  wconst = x[0]
          #  stability_fraction = x[1]
          #  slope_c = x[2]
          #  slope_exp1 =x[3]
          #  slope_exp2 = x[4]
          #  outputdict = run_eped_analysis(casedict, eq_model, karhu_model, dataset, wconst=wconst, 
          #                                                                 stability_fraction=stability_fraction, slope_c=slope_c, slope_exp1=slope_exp1, 
          #                                                                 slope_exp2=slope_exp2)
          #  summary = -torch.sum(torch.abs(outputdict['te_target'][20:50] - outputdict['te_pred'][20:50]))
         #   return summary
       # initial = torch.rand(ninitial,5)*(bounds[:,1] - bounds[:,0]) + bounds[:,0]
        #y_in = torch.zeros(ninitial)
        #results = []
        #with Pool(processes=6) as pool:
      #  for i in range(ninitial):
      #      y_in[i] = optimization_function(initial[i,:])
       # y_vals = y_in.to(torch.float64).unsqueeze(0)
     #   x_vals = initial.to(torch.float64)
     #   for i in tqdm.tqdm(range(20)):
      #      gp = SingleTaskGP(train_X = x_vals, train_Y=y_vals.T, input_transform=Normalize(d=5))
      #      mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
      #      fit_gpytorch_mll(mll)
      #      logEI = qLogExpectedImprovement(model=gp, best_f=y_in.max())
       #     bounds_norm = torch.stack([torch.zeros(5), torch.ones(5)]).to(torch.float64)
       #     candidates, acq_value = optimize_acqf(
       #         logEI, bounds=bounds.T, q=5, num_restarts=20, raw_samples=40,
       #         )
       #     for candidate in candidates:
       #         new_y = optimization_function(candidate)
       #         x_vals = torch.cat((x_vals, candidate.unsqueeze(0)))
       #         y_vals = torch.cat((y_vals.T, new_y.unsqueeze(0).unsqueeze(0)))
      #          y_vals = y_vals.T
      #  idx = torch.argmax(y_vals)
      #  x = x_vals[idx,:]
       # print(x, y_vals[:,idx])
       # wconst = x[0]
       # stability_fraction = x[1]
       # slope_c = x[2]
       # slope_exp1 =x[3]
       # slope_exp2 = x[4]
       # outputdict = run_eped_analysis(casedict, eq_model, karhu_model, dataset, wconst=wconst, 
        #                                                                   stability_fraction=stability_fraction, slope_c=slope_c, slope_exp1=slope_exp1, 
       #                                                                    slope_exp2=slope_exp2)
    
    #plt.figure(1)
    #plt.plot(x0, outputdict['te_target'],'k')
    #plt.plot(x0, outputdict['te_pred'],'r')
    #plt.savefig('test.svg')
    #plt.close()
           
        

