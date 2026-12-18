import torch
import matplotlib.pyplot as plt
from eped_tools import run_eped_analysis
import pickle as pkl
from botorch.models import SingleTaskGP
from botorch.models.transforms import Normalize, Standardize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition import qLogExpectedImprovement
from botorch.optim import optimize_acqf
import tqdm
import os

from karhu.gmax import load_model, load_model_eq_params


if  __name__ == '__main__':
    experimental_data = '/dataset/project_2020669/JET_pdb/utils/lorenzo_fits.pkl'
    karhu_model_dir = '/scratch/project_2009007/ambrunc/dev_karhu/karhu/models/model_20261209_104855_jpdb'
    eq_model_dir = '/scratch/project_2009007/ambrunc/dev_karhu/karhu/models/model_20261209_114349_jpdb'

    karhu_model, karhu_model_config = load_model(karhu_model_dir)
    karhu_scaling_params = karhu_model_config["scaling_params"]
    # print(karhu_scaling_params)
    eq_model, eq_model_config = load_model_eq_params(eq_model_dir)
    eq_scaling_params = eq_model_config["scaling_params"]
    print(eq_scaling_params)

    x0 = torch.linspace(0.9, 1.0, 64)
    with open(experimental_data, 'rb') as fid1:
        data1 = pkl.load(fid1)
    # bounds = torch.tensor([[0.04, 0.15], [1.0, 1.2], [1.0, 10000.0], [1.0, 1.5], [1.0, 1.5]])
    # bounds = torch.tensor([[0.04, 0.15], [0.2, 1.2]])
    bounds = torch.tensor([[0.5, 8.0], [0.8, 1.2]], dtype=torch.float32)

    ninitial = 10

    for key in data1.keys():
        print(key)
        # Start every case from empty histories (shapes match the stored format:
        # x_vals is (n, 2), y_vals is (1, n)).
        x_vals = torch.empty(0, 2, dtype=torch.float32)
        y_vals = torch.empty(1, 0, dtype=torch.float32)
        result_path = os.path.join(key, 'resultdictionary_den.pkl')
        if os.path.exists(result_path):
            with open(result_path, 'rb') as fid:
                data2 = pkl.load(fid)

            # Good samples exist already
            y_vals = data2['y'].to(torch.float32)
            x_vals = data2['x'].to(torch.float32)
            idx = torch.argmax(y_vals)
            x = x_vals[idx, :]

            # Skip cases whose best wconst is not one of the known values
            # if torch.max(data2['y']) > - 200:
            # if float(torch.abs(x[0] - 2.0)) > 1e-4:
            #     if float(torch.abs(x[0] - 6.0)) > 1e-4:
            #         if float(torch.abs(x[0] - 1.0)) > 1e-4:
            #             print('Skipping: ', key)
            #             continue
        # else:
        #     print(f"Missing existing resultdictionary.pkl for ({key})")    
        os.makedirs(key, exist_ok=True)
        casedict = data1[key]

        def optimization_function(x):
            wconst = x[0]
            stability_fraction = x[1]
            #            slope_c = x[2]
            #           slope_exp1 =x[3]
            #            slope_exp2 = x[4]
            slope_c = torch.tensor(2000)
            # slope_c = torch.tensor(0)
            slope_exp1 = torch.tensor(1.0)
            slope_exp2 = torch.tensor(1.0)

            outputdict = run_eped_analysis(
                casedict, eq_model, karhu_model,
                eq_scaling_params, wconst=wconst,
                stability_fraction=stability_fraction,
                slope_c=slope_c, slope_exp1=slope_exp1,
                slope_exp2=slope_exp2, dengrad=2)
            summary = -torch.sum(
                torch.abs(outputdict['te_target'] - outputdict['te_pred']))
            return summary.to(torch.float32)
        # initial = torch.rand(ninitial,5)*(bounds[:,1] - bounds[:,0]) + bounds[:,0]
        initial = torch.rand(
            ninitial, 2, dtype=torch.float32)*(bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]
        y_in = torch.zeros(ninitial, dtype=torch.float32)
        # results = []
        # with Pool(processes=6) as pool:
        for i in range(ninitial):
            y_in[i] = optimization_function(initial[i, :])

        y_vals1 = y_in.unsqueeze(0)
        x_vals1 = initial
        x_vals = torch.cat((x_vals, x_vals1))
        y_vals = torch.cat((y_vals.T, y_vals1.T))
        y_vals = y_vals.T

        for i in tqdm.tqdm(range(10)):
            # gp = SingleTaskGP(train_X = x_vals, train_Y=y_vals.T, input_transform=Normalize(d=5))
            # GP fitting and acquisition optimization need double precision
            # (float32 gives NaN gradients); the objective stays float32.
            gp = SingleTaskGP(
                train_X=x_vals.double(), train_Y=y_vals.T.double(),
                input_transform=Normalize(d=2),
                outcome_transform=Standardize(m=1))
            mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
            fit_gpytorch_mll(mll)
            logEI = qLogExpectedImprovement(model=gp, best_f=y_vals.max().double())
            candidates, acq_value = optimize_acqf(
                logEI, bounds=bounds.T.double(), q=2, num_restarts=20,
                raw_samples=40)
            candidates = candidates.float()
            for candidate in candidates:
                new_y = optimization_function(candidate)
                x_vals = torch.cat((x_vals, candidate.unsqueeze(0)))
                y_vals = torch.cat((y_vals.T, new_y.unsqueeze(0).unsqueeze(0)))
                y_vals = y_vals.T
            candidates = torch.rand(
                3, 2, dtype=torch.float32)*(bounds[:, 1] - bounds[:, 0]) + bounds[:, 0]
            for candidate in candidates:
                new_y = optimization_function(candidate)
                x_vals = torch.cat((x_vals, candidate.unsqueeze(0)))
                y_vals = torch.cat((y_vals.T, new_y.unsqueeze(0).unsqueeze(0)))
                y_vals = y_vals.T

        idx = torch.argmax(y_vals)
        x = x_vals[idx, :]
        print(x, y_vals[:, idx])
        wconst = x[0]
        stability_fraction = x[1]
        # slope_c = x[2]
        # slope_exp1 =x[3]
        # slope_exp2 = x[4]
        slope_c = torch.tensor(2000)
        # slope_c = torch.tensor(0)
        slope_exp1 = torch.tensor(1.0)
        slope_exp2 = torch.tensor(1.0)

        outputdict = run_eped_analysis(
            casedict, eq_model, karhu_model, eq_scaling_params, wconst=wconst,
            stability_fraction=stability_fraction,
            slope_c=slope_c, slope_exp1=slope_exp1,
            slope_exp2=slope_exp2, dengrad=2)
        for k in ('te_target', 'te_pred', 'te_ins'):
            t = outputdict[k]
            print(k, t.shape, float(t.min()), float(t.max()))

        print("Plotting...")
        plt.figure(1)
        plt.plot(x0, outputdict['te_target'], 'k', label="Te target")
        plt.plot(x0, outputdict['te_pred'], 'r', label="Te predicted")
        plt.plot(x0, outputdict['te_ins'], 'r--', label="Te ins")
        plt.xlabel(r'$\Psi_n$')
        plt.ylabel(r'$T_e$ (eV)')
        plt.legend()
        ymax = int(torch.max(outputdict['te_ins']))
        ymax1 = int(torch.max(outputdict['te_pred']))
        ymax = max(ymax, ymax1)
        plt.ylim(0, ymax)
        plt.xlim(0.9, 1.0)
        plt.gca().set_aspect(0.1/ymax)
        plt.savefig(
            os.path.join(
                key,
                f'profile_comparison_wconst{float(wconst):.3f}'
                f'_stabfrac{float(stability_fraction):.3f}.svg'))
        plt.close()

        # xs = np.array(x_vals)
        # ys = np.array(y_vals.squeeze())
        xgrid = torch.linspace(2.0, 6.0, 100)
        ygrid = torch.linspace(0.2, 1.2, 100)
        # #xgrid = torch.linspace(-1, 1.0,100)
        # #ygrid =torch.linspace(-1, 1.0, 100)
        # triang = tri.Triangulation(xs[:,0], xs[:,1])
        # interpolator = tri.LinearTriInterpolator(triang, ys)
        Xi, Yi = torch.meshgrid(xgrid, ygrid)
        # x_in = torch.cat((Xi.reshape(10000,1), Yi.reshape(10000,1)),axis=1)
        resultdict = {'x': x_vals, 'y': y_vals}
        fid = open(key+'/resultdictionary_den.pkl', 'wb')
        pkl.dump(resultdict, fid)
        fid.close()
        gp = SingleTaskGP(
            train_X=x_vals, train_Y=y_vals.T, input_transform=Normalize(d=2))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)
        Zi = torch.zeros(100, 100)
        for ii in range(100):
            for jj in range(100):
                Zi[jj, ii] = gp.posterior(
                    torch.tensor([Xi[ii, jj], Yi[ii, jj]]).unsqueeze(0)).mean
        plt.figure(1)
        plt.contourf(
            xgrid.detach().numpy(), ygrid.detach().numpy(),
            Zi.detach().numpy(), levels=14, cmap='jet')
        plt.gca().set_aspect(4.0/1.0)
        plt.xlabel('Ballooning critical pedestal multiplier')
        plt.ylabel('Fraction of ideal MHD boundary')
        plt.savefig(
            os.path.join(
                key,
                f'contourf_total_abs_err_{-float(torch.max(y_vals)):.1f}eV.svg'))
        plt.close()

        # ---- Save all evaluated points -------------------------------------
        resultdict = {'x': x_vals, 'y': y_vals}
        with open(os.path.join(key, 'resultdictionary_den.pkl'), 'wb') as fid:
            pkl.dump(resultdict, fid)

        # ---- Fit the final GP surrogate ------------------------------------
        gp = SingleTaskGP(
            train_X=x_vals.double(),
            train_Y=y_vals.T.double(),
            input_transform=Normalize(d=2),
            outcome_transform=Standardize(m=1))
        mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
        fit_gpytorch_mll(mll)

        # ---- Evaluate the posterior mean on a grid -------------------------
        # Use the full search bounds so every sampled point is visible.
        xmin, xmax = bounds[0].tolist()
        ymin, ymax_b = bounds[1].tolist()
        xgrid = torch.linspace(xmin, xmax, 100, dtype=torch.float32)
        ygrid = torch.linspace(ymin, ymax_b, 100, dtype=torch.float32)
        Xi, Yi = torch.meshgrid(xgrid, ygrid, indexing='ij')

        # One batched call instead of 10,000 single-point calls.
        # Flattened order: index = i*100 + j  ->  (xgrid[i], ygrid[j])
        grid = torch.stack([Xi.reshape(-1), Yi.reshape(-1)], dim=-1)
        with torch.no_grad():
            mean = gp.posterior(grid.double()).mean.reshape(100, 100).float()
        Zi = mean.T  # rows = y, columns = x, as contourf expects

        # Clip the color range to the best 90% of observed values so outliers
        # don't compress the detail near the optimum.
        # Plot the mean absolute Te error per point (eV), colorbar from 0
        npts = outputdict['te_target'].numel()
        Zi = -Zi / npts
        err_obs = -y_vals.flatten() / npts
        vmax = float(torch.quantile(err_obs, 0.9))
        vmax = max(vmax, 1e-6)
        levels = torch.linspace(0.0, vmax, 15).numpy()
        Zi_clipped = Zi.clamp(min=0.0, max=vmax)

        # ---- Plot ----------------------------------------------------------
        fig, ax = plt.subplots()
        cs = ax.contourf(
            xgrid.numpy(), ygrid.numpy(), Zi_clipped.numpy(),
            levels=levels, cmap='jet_r', extend='max')
        cbar = fig.colorbar(cs, ax=ax)
        cbar.set_label(r'Mean $|T_{e,target}-T_{e,pred}|$ per point (eV)')

        # Sampled points, with the best one highlighted
        xs = x_vals.detach().numpy()
        ax.scatter(xs[:, 0], xs[:, 1], c='k', s=8, label='samples')
        best_idx = int(torch.argmax(y_vals))
        ax.scatter(
            xs[best_idx, 0], xs[best_idx, 1], marker='*', s=150,
            c='w', edgecolors='k', label='best')
        # Sample whose Te ins profile best matches the Te target
        ins_err = torch.zeros(len(x_vals))
        for n_s, xs_n in enumerate(x_vals):
            out_n = run_eped_analysis(
                casedict, eq_model, karhu_model, eq_scaling_params,
                wconst=xs_n[0], stability_fraction=xs_n[1],
                slope_c=torch.tensor(2000), slope_exp1=torch.tensor(1.0),
                slope_exp2=torch.tensor(1.0), dengrad=2)
            ins_err[n_s] = torch.sum(
                torch.abs(out_n['te_target'] - out_n['te_ins']))
        ins_idx = int(torch.argmin(ins_err))
        ax.scatter(
            xs[ins_idx, 0], xs[ins_idx, 1], marker='o', s=120,
            facecolors='none', edgecolors='k', linewidths=2,
            label='best Te ins')
        ax.legend(loc='upper right')

        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax_b)
        ax.set_aspect((xmax - xmin) / (ymax_b - ymin))  # square axes
        ax.set_xlabel('Ballooning critical pedestal multiplier')
        ax.set_ylabel('Fraction of ideal MHD boundary')

        best_val = -y_vals.max().item() / npts
        fig.savefig(
            os.path.join(key, f'contourf_best_fit_den_{best_val:.1f}.svg'),
            bbox_inches='tight')
        plt.close(fig)

        break
