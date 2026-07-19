
import time
from concurrent.futures import ProcessPoolExecutor;
import numpy as np;
import CoolProp.CoolProp as CP;

from Overall_GlobalVariable import *;

import RG_GlobalVariable as rg;
from MC_GlobalVariable import length_mc, width_mc, width_channel_mc, height_fin_mc, thickness_mc;
from MC_GlobalVariable import n_dimension_first as n_dimension_first_mc
import COND_GlobalVariable as cond;


from RG_Main_MP import RG_SinglePassage;
from MC_Main_MP import MC;
from COND_Main_MP import COND_SinglePassage;

import pandas as pd;

##################################################################################################################################################################
##################################################################################################################################################################

def obj_third(_row, iter_times_third, RG_Inputvar_Second_Guess, RG_INPUTVAR_FIRST_GUESS, Ts_Guess, MC_INPUTVAR_FIRST_GUESS, COND_Inputvar_Second_Guess, COND_INPUTVAR_FIRST_GUESS, Inputvar_Third, qhf_base_mc):

    
    output_path = f"task_{_row:04d}.txt"
    print(output_path)
    
    Tr_rv = Inputvar_Third[0];                                                    # 储罐温度
    dltpr_pump = Inputvar_Third[1];                                               # 泵流量
    ir_out_cond = ir_in_rv = Inputvar_Third[2];                                   # 储液器入口焓（冷凝器出口焓）                      
    ir_in_rgh = Inputvar_Third[4];                                                # 回热器热端入口焓（对比蒸发器模型计算值！）
    ir_in_cond = ir_out_rgh = ir_in_rgh - Inputvar_Third[6];                      # 回热器热端出口焓（冷凝器入口焓）
    
    pr_in_pump = pr_rv = CP.PropsSI('P', 'T', Tr_rv, 'Q', 0, RefText);            # 泵入口 & 储液罐压力（对比冷凝器模型计算值！）
    pr_in_rgc = pr_out_pump = pr_in_pump + dltpr_pump;                            # 回热器冷端入口压力（泵出口压力）
    pr_in_rgh = pr_in_rgc - Inputvar_Third[3];                                    # 回热器热端入口压力（对比蒸发器模型计算值！）
    pr_out_rgh = pr_in_rgh - Inputvar_Third[5];                                   # 回热器热端出口压力（对比回热器模型计算值！）

    # 回热器迭代（回热器热端出口是冷凝器入口）(in_rgc, out_rgc, in_rgh, out_rgh(in_cond))
    ir_in_pump = ir_in_rv + (qhr_heater_rv + hr_rv * (T_ambient - Tr_rv) * as_envelope_rv) / qmr_pump;
    sr_in_pump = CP.PropsSI('S', 'P', pr_in_pump, 'H', ir_in_pump, RefText);    
    ir_in_rgc = ir_out_pump = CP.PropsSI('H', 'P', pr_in_rgc, 'S', sr_in_pump, RefText); 
    Tr_in_rgc =  CP.PropsSI('T', 'P', pr_in_rgc, 'H', ir_in_rgc, RefText);
    irl_out_rgh = CP.PropsSI('H', 'P', pr_out_rgh, 'Q', 0, RefText);
    irg_out_rgh = CP.PropsSI('H', 'P', pr_out_rgh, 'Q', 1, RefText);
    if ir_out_rgh < irl_out_rgh:
        flag_subcooled = True
        Tr_out_rgh = CP.PropsSI('T', 'P', pr_out_rgh, 'H', ir_out_rgh, RefText);
        Trsat_out_rgh = CP.PropsSI('T', 'P', pr_out_rgh, 'Q', 0, RefText);
        dltTCr_out_rgh = Trsat_out_rgh - Tr_out_rgh;
        xr_out_rgh = 0;
    else:
        flag_subcooled = False
        Tr_out_rgh = CP.PropsSI('T', 'P', pr_out_rgh, 'H', ir_out_rgh, RefText);
        xr_out_rgh = CP.PropsSI('Q', 'P', pr_out_rgh, 'H', ir_out_rgh, RefText);
        dltTCr_out_rgh = 0;

    with open(output_path, 'a', encoding='utf-8') as f:
        line = ( f"RG_Input: {iter_times_third}, {RG_Inputvar_Second_Guess}, {pr_in_rgh}, {ir_in_rgh}, {Tr_out_rgh}, \
                             {dltTCr_out_rgh}, {xr_out_rgh}, {qmr_pump}, {Tr_in_rgc}, {pr_in_rgc}, {flag_subcooled}\n" )
        f.write(line)
        
    RG_Inputvar_Second_Final, RG_INPUTVAR_FIRST_FINAL, qmr_rg, Otherpara_TempC_RG, Otherpara_PressC_RG, Otherpara_TempR_RG, Otherpara_PressR_RG, Otherpara_Thermo_RG = \
    RG_SinglePassage(_row, iter_times_third, RG_Inputvar_Second_Guess, RG_INPUTVAR_FIRST_GUESS, pr_in_rgh, ir_in_rgh, dltTCr_out_rgh, xr_out_rgh, qmr_pump, Tr_in_rgc, pr_in_rgc, flag_subcooled);   # qmr_rg ?    
    
    # 微通道冷板入口管压降    
    pr_in_sp_pipe = pr_out_rgc = Otherpara_PressC_RG[0][0];
    Tr_in_sp_pipe = Tr_out_rgc = Otherpara_TempC_RG[1][0] + 273.15;
    ir_in_sp_pipe = ir_out_rgc = CP.PropsSI('H', 'P', pr_out_rgc, 'T', Tr_out_rgc, RefText);

    rour = CP.PropsSI('D', 'P', pr_in_sp_pipe, 'T', Tr_in_sp_pipe, RefText);
    mur = CP.PropsSI('V', 'P', pr_in_sp_pipe, 'T', Tr_in_sp_pipe, RefText);
    qmfr_pipe = qmr_pump / ar_section_pipe;
    Rer = qmfr_pipe * D_h_pipe / mur;    
    if Rer < 2000:
        fr = 64 / Rer;       
    elif Rer > 2100:
        fr = 0.3164 * Rer ** (-0.25);       
    else:
        fr1 = 64 / 2000;
        fr2 = 0.3164 * 2100 ** (-0.25);
        fr = (fr1 * (2100 - Rer) + fr2 * (Rer - 2000)) / 100;       
    dltp_sp_pipe = 0.5 * fr * qmfr_pipe ** 2 / rour * (lr_sp_pipe / D_h_pipe);
    pr_in_mc = pr_out_sp_pipe = pr_in_sp_pipe - dltp_sp_pipe
    ir_in_mc = ir_out_sp_pipe = ir_in_sp_pipe
    #print("ATTENTION", Otherpara_TempC_RG)

    # 微通道迭代（动态-上一时刻工况）
    MC_INPUTVAR_FIRST_FINAL, Pr_MC, Ir_MC, Xr_MC, Hr_MC, Dp_Dz_MC, Ts_MC, Xr_Di_MC, Yt_MC = \
    MC(_row, RefText, nz_mc, iter_times_third, Ts_Guess, MC_INPUTVAR_FIRST_GUESS, qhf_base_mc, pr_in_mc, ir_in_mc, qmr_pump)    

    # 微通道冷板出口管压降
    pr_in_tp_pipe = pr_out_mc = Pr_MC[-1];
    ir_in_tp_pipe = ir_out_mc = Ir_MC[-1];
    xr_in_tp_pipe = CP.PropsSI('Q', 'P', pr_in_tp_pipe, 'H', ir_in_tp_pipe, RefText);
    if xr_in_tp_pipe < 0:
        xr_in_tp_pipe = 0;
    with open(output_path, 'a', encoding='utf-8') as f:
        line = ( f"pout_mc, {pr_out_mc:.4f}\n"
                 f"xr_in_tp_pipe, {xr_in_tp_pipe:.4f}\n" )
        f.write(line)

    rour_f = CP.PropsSI('D', 'P', pr_in_tp_pipe, 'Q', 0, RefText);
    rour_g = CP.PropsSI('D', 'P', pr_in_tp_pipe, 'Q', 1, RefText);
    mur_f = CP.PropsSI('V', 'P', pr_in_tp_pipe, 'Q', 0, RefText);
    mur_g = CP.PropsSI('V', 'P', pr_in_tp_pipe, 'Q', 1, RefText);
    
    Rer_fo = qmfr_pipe * D_h_pipe / mur_f;
    Rer_go = qmfr_pipe * D_h_pipe / mur_g;
    Rer_f = Rer_fo * (1 - xr_in_tp_pipe);
    Rer_g = Rer_go * xr_in_tp_pipe 

    if Rer_f < 2000:
        f_f = 64 / Rer_f;       
    elif Rer_f > 2100:
        f_f = 0.3164 * Rer_f ** (-0.25);       
    else:
        f_f1 = 64 / 2000;
        f_f2 = 0.3164 * 2100 ** (-0.25);
        f_f = (f_f1 * (2100 - Rer_f) + f_f2 * (Rer_f - 2000)) / 100;
    dltp_f = 0.5 * f_f * np.power(qmfr_pipe * (1 - xr_in_tp_pipe),2) * lr_tp_pipe / D_h_pipe / rour_f;

    if xr_in_tp_pipe < 1e-5:
        dltp_tp_pipe = dltp_f;

    else:
        if Rer_g < 2000:
            f_g = 64 / Rer_g;
            C1 = 5;    C2 = 12;
        elif Rer_g > 2100:
            f_g = 0.3164 * Rer_g ** (-0.25);
            C1 = 10;   C2 = 20;
        else:
            f_g1 = 64 / 2000;
            f_g2 = 0.3164 * 2100 ** (-0.25);
            f_g = (f_g1 * (2100 - Rer_g) + f_g2 * (Rer_g - 2000)) / 100;
            C1 = 0.05 * (2100 - Rer_g) + 0.1 * (Rer_g - 2000);
            C2 = 0.12 * (2100 - Rer_g) + 0.2 * (Rer_g - 2000);

        if Rer_f < 2000:
            C = C1;
        elif Rer_f > 2100:
            C = C2;
        else:
            C = (C1 * (2100 - Rer_f) + C2 * (Rer_f - 2000)) / 1000;       
        
        dltp_g = 0.5 * f_g * np.power(qmfr_pipe * xr_in_tp_pipe, 2)  * lr_tp_pipe / D_h_pipe / rour_g;
        X = np.power(dltp_f / dltp_g, 0.5);
        fi_f = np.power(1 + C / X + 1 / X / X, 0.5);
        dltp_tp_pipe = dltp_f * np.power(fi_f, 2);

    with open(output_path, 'a', encoding='utf-8') as f:
        line = ( f"dltp_tp_pipe, {dltp_sp_pipe:.4f}, {dltp_f:.4f}, {dltp_tp_pipe:.4f}\n");
        f.write(line)
    pr_out_tp_pipe = pr_in_tp_pipe - dltp_tp_pipe;
    ir_out_tp_pipe = ir_in_tp_pipe;
 
    # 冷凝器迭代
    pr_in_cond = Otherpara_PressR_RG[-1][-1];       # = pr_out_rgh ?
    Tr_out_cond = CP.PropsSI('T', 'P', pr_in_pump, 'H', ir_out_cond, RefText);    
    Trsat_out_cond = CP.PropsSI('T', 'P', pr_in_pump, 'Q', 0, RefText);
    dltTCr_out_cond = Trsat_out_cond - Tr_out_cond;
    
    with open(output_path, 'a', encoding='utf-8') as f:
        line = ( f"dltTCr_out_cond, {dltTCr_out_cond:.4f}, {dltp_f:.4f}, {dltp_tp_pipe:.4f}\n");
        f.write(line)

    COND_Inputvar_Second_Final, COND_INPUTVAR_FIRST_FINAL, qmr_cond, Otherpara_TempC_COND, Otherpara_PressC_COND, Otherpara_TempR_COND, Otherpara_PressR_COND, Otherpara_Thermo_COND = \
    COND_SinglePassage(_row, iter_times_third, COND_Inputvar_Second_Guess, COND_INPUTVAR_FIRST_GUESS, pr_in_cond, ir_in_cond, dltTCr_out_cond, 0, cond.Tc_in_true, cond.pc_in_true, True);
    pr_out_cond = Otherpara_PressR_COND[-1][-1];     # = pr_in_pump ?

    # 储液罐迭代
    lmtr_out_cond = CP.PropsSI('L', 'P', pr_in_pump, 'H', ir_out_cond, RefText);
    qhr_rv = hr_rv * (Tr_rv - T_ambient) * as_envelope_rv + (lmt_pipe * as_section_pipe + lmtr_out_cond * ar_section_pipe) * (Tr_rv - Tr_out_cond) / lr_rv;

    # 迭代变量
    Outputvar_Third = [qmr_rg - qmr_pump, qmr_cond - qmr_pump, pr_out_rgh - pr_in_cond, pr_out_cond - pr_in_pump, pr_out_tp_pipe - pr_in_rgh, ir_out_tp_pipe - ir_in_rgh, qhr_heater_rv - qhr_rv];

    PressR_PIPE = [pr_in_sp_pipe, pr_out_sp_pipe, pr_in_tp_pipe, pr_out_tp_pipe];
    ThermoR_PIPE = [ir_in_sp_pipe, ir_out_sp_pipe, ir_in_tp_pipe, ir_out_tp_pipe];
    
    return Outputvar_Third, RG_Inputvar_Second_Final, RG_INPUTVAR_FIRST_FINAL, MC_INPUTVAR_FIRST_FINAL, COND_Inputvar_Second_Final, COND_INPUTVAR_FIRST_FINAL, \
           ir_in_pump, ir_in_rgc, Otherpara_TempC_RG, Otherpara_PressC_RG, Otherpara_TempR_RG, Otherpara_PressR_RG, Otherpara_Thermo_RG, \
           Pr_MC, Ir_MC, Xr_MC, Hr_MC, Dp_Dz_MC, Ts_MC, Xr_Di_MC, Yt_MC, PressR_PIPE, ThermoR_PIPE, \
           Otherpara_TempC_COND, Otherpara_PressC_COND, Otherpara_TempR_COND, Otherpara_PressR_COND, Otherpara_Thermo_COND;

##################################################################################################################################################################
##################################################################################################################################################################

def obj_third_wrapper(args):

    import traceback
    print("ATTENION!!", args)
    
    try:
        return obj_third(*args)
    except Exception as e:
        error_msg = f"Task {args[0]} failed: {type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        # 写入独立错误日志
        with open(f"error_task_{args[0]:04d}.log", "w") as f:
            f.write(error_msg)
        raise

# 迭代不同热流密度下的运行工况

if __name__ == "__main__":

    t_start = t_start0 = time.time();

    data_rg = {
            'n_plate_rg': [rg.n_plate_hx],
            'dp_rg': [rg.dp_hx * 1000],
            'lp_rg': [rg.lp_hx * 1000],
            'w_rg': [rg.w_hx * 1000],
            'b_rg': [rg.b_hx * 1000],
            'gama_rg': [rg.gama_hx * 1000]
          }

    data_mc = {
              'length_mc': [length_mc * 1000],
              'width_mc': [width_mc * 1000],
              'width_channel_mc': [width_channel_mc * 1000],
              'height_fin_mc': [height_fin_mc * 1000],
              'thickness_mc': [thickness_mc * 1000]
              }

    data_cond = {
                 'CoolText': [cond.CoolText],
                 'pc_in': [cond.pc_in_true],
                 'Tc_in': [cond.Tc_in_true],
                 'qvc': [cond.qvc],
                 'n_plate_cond': [cond.n_plate_hx],
                 'dp_cond': [cond.dp_hx * 1000],
                 'lp_cond': [cond.lp_hx * 1000],
                 'w_cond': [cond.w_hx * 1000],
                 'b_cond': [cond.b_hx * 1000],
                 'gama_cond': [cond.gama_hx * 1000]
            }
        
    df_rg = pd.DataFrame(data_rg);
    df_mc = pd.DataFrame(data_mc);
    df_cond = pd.DataFrame(data_cond);
    with pd.ExcelWriter('Geometric.xlsx', engine = 'openpyxl', mode = 'a', if_sheet_exists = 'overlay') as writer:
        df_rg.round(2).to_excel(writer, sheet_name = 'RG_Parameters', index = False)
        df_mc.round(2).to_excel(writer, sheet_name = 'MC_Parameters', index = False);
        df_cond.round(2).to_excel(writer, sheet_name = 'COND_Parameters', index = False)


    # Initialization
    iter_times_third = 0;

    RG_Inputvar_Second_Guess = [];
    RG_INPUTVAR_FIRST_GUESS = np.zeros((0, 0));
    
    Ts_Guess = [];
    for _position in range(nz_mc + 2):
        Ts_Guess.append(Tr_rv_guess + dltTs_mc_guess);
    MC_INPUTVAR_FIRST_GUESS = np.zeros((0, 0));
    
    COND_Inputvar_Second_Guess = [];
    COND_INPUTVAR_FIRST_GUESS = np.zeros((0,0));
    
    Inputvar_Third_Itr = [Tr_rv_guess, dltpr_pump_guess, ir_in_rv_guess, dltpr_rgc_mc_guess, ir_in_rgh_guess, dltpr_rgh_guess, ir_in_rgh_guess - ir_in_cond_guess];
    Inputvar_Third_Nearby = [0] * n_dimension_third;
    
    while True:
        if iter_times_third >= iter_times_third_fast:
            relaxation_factor_third = relaxation_factor_third_fast;
            
        iter_times_third = iter_times_third + 1;
        OUTPUTVAR_THIRD = np.zeros((0, n_dimension_third));
        
        if iter_times_third == 1:
            Inputvar_Third_Bfr = [0] * n_dimension_third
            for _dimension in range(n_dimension_third):
                if _dimension == 1:
                    Inputvar_Third_Bfr[_dimension] = Inputvar_Third_Itr[_dimension] * 1.02;
                else:
                    Inputvar_Third_Bfr[_dimension] = Inputvar_Third_Itr[_dimension] * 1.002;
                   

        args = [];
        args.append((0, iter_times_third, RG_Inputvar_Second_Guess, RG_INPUTVAR_FIRST_GUESS,
                     Ts_Guess, MC_INPUTVAR_FIRST_GUESS,
                     COND_Inputvar_Second_Guess, COND_INPUTVAR_FIRST_GUESS,
                     Inputvar_Third_Itr, qhf_base_mc));
        
        for _row in range(n_dimension_third):
            for _column in range(n_dimension_third):
                if _column == _row:
                    Inputvar_Third_Nearby[_column] = Inputvar_Third_Bfr[_column]
                else:
                    Inputvar_Third_Nearby[_column] = Inputvar_Third_Itr[_column]
            args.append((_row + 1, iter_times_third, RG_Inputvar_Second_Guess, RG_INPUTVAR_FIRST_GUESS,
                         Ts_Guess, MC_INPUTVAR_FIRST_GUESS,
                         COND_Inputvar_Second_Guess, COND_INPUTVAR_FIRST_GUESS,
                         Inputvar_Third_Nearby.copy(), qhf_base_mc));

        
        try:
            #with ThreadPoolExecutor(max_workers = 4) as executor:
            with ProcessPoolExecutor(max_workers = 3) as executor:
                results = list(executor.map(obj_third_wrapper, args));

        except Exception as e:
            print(f"错误类型: {type(e).__name__}\n");
            print(f"{str(e)}\n");
          
        for _row in range(n_dimension_third + 1):

            if _row == 0:
                Outputvar_Third_Itr, RG_Inputvar_Second_Final, RG_INPUTVAR_FIRST_FINAL, MC_INPUTVAR_FIRST_FINAL, COND_Inputvar_Second_Final, COND_INPUTVAR_FIRST_FINAL, \
                ir_in_pump, ir_in_rgc, Otherpara_TempC_RG, Otherpara_PressC_RG, Otherpara_TempR_RG, Otherpara_PressR_RG, Otherpara_Thermo_RG, \
                Pr_MC, Ir_MC, Xr_MC, Hr_MC, Dp_Dz_MC, Ts_MC, Xr_Di_MC, Yt_MC, PressR_PIPE, ThermoR_PIPE, \
                Otherpara_TempC_COND, Otherpara_PressC_COND, Otherpara_TempR_COND, Otherpara_PressR_COND, Otherpara_Thermo_COND = results[_row]
                OUTPUTVAR_THIRD = np.vstack((OUTPUTVAR_THIRD, Outputvar_Third_Itr));

            else:
                Outputvar_Third_Nearby, *_ = results[_row] 
                OUTPUTVAR_THIRD = np.vstack((OUTPUTVAR_THIRD, Outputvar_Third_Nearby));
            
        print(iter_times_third, 'OUTPUTVAR_THIRD_234', OUTPUTVAR_THIRD)
        if (iter_times_third > 3 and max(np.abs(Outputvar_Third_Itr)) < 1):
            t_end = time.time();
            print("TIMES", iter_times_third, t_end - t_start, t_end - t_start0);
            t_start = t_end;
            break;
            

    ##################################基于不同迭代量计算目标函数矩阵###########################################
        
        MATRIX_THIRD = np.zeros((n_dimension_third,n_dimension_third))
        for _row in range(n_dimension_third):
            for _column in range(n_dimension_third):
                MATRIX_THIRD[_row][_column] = (OUTPUTVAR_THIRD[_column + 1][_row] - OUTPUTVAR_THIRD[0][_row]) / (Inputvar_Third_Bfr[_column] - Inputvar_Third_Itr[_column])
        print(iter_times_third, 'MATRIX_THIRD_243', iter_times_third, MATRIX_THIRD)
        
        Outputvar_Third_Itr = np.array([Outputvar_Third_Itr]);
        Inputvar_Third_Itr = np.array([Inputvar_Third_Itr]);
        Inputvar_Third_Bfr = Inputvar_Third_Itr;
        Inputvar_Third_Itr = (- np.dot(np.linalg.inv(MATRIX_THIRD), Outputvar_Third_Itr.T) * relaxation_factor_third + Inputvar_Third_Bfr.T).T;
        n_power_third = 1;
        if Inputvar_Third_Itr[0][0] < 0:
            n_power_third = n_power_third + 1
            Inputvar_Third_Itr = (- np.dot(np.linalg.inv(MATRIX_THIRD), Outputvar_Third_Itr.T) * relaxation_factor_third ** n_power_third + Inputvar_Third_Bfr.T).T;
        Inputvar_Third_Bfr = Inputvar_Third_Bfr.reshape(-1);
        Inputvar_Third_Itr = Inputvar_Third_Itr.reshape(-1);
        print(iter_times_third, 'Inputvar_Third_Itr_254', Inputvar_Third_Bfr);
        print(iter_times_third, 'Inputvar_Third_Itr_Temp_255', n_power_third, Inputvar_Third_Itr);

        t_end = time.time();
        print("TIMES", iter_times_third, t_end - t_start, t_end - t_start0);
        t_start = t_end;
        
        RG_Inputvar_Second_Guess = RG_Inputvar_Second_Final[:];
        RG_INPUTVAR_FIRST_GUESS = RG_INPUTVAR_FIRST_FINAL.copy();
        Ts_Guess = Ts_MC[:]
        MC_INPUTVAR_FIRST_GUESS = MC_INPUTVAR_FIRST_FINAL.copy();
        COND_Inputvar_Second_Guess = COND_Inputvar_Second_Final[:];
        COND_INPUTVAR_FIRST_GUESS = COND_INPUTVAR_FIRST_FINAL.copy();


        #########################################################输出前处理及输出#####################################################
            
    Zr_Sum = [-0.1, 0];
    Xr_Sum = [0, 0];
    Xr_Di_Sum = [0, 0];
    Hr_Sum = [0, 0];
    Yt_Sum = [0, 0];
    Tw_Sum = [0, 0];
   
    Pr_Sum = [];
    Pr_Sum.append(CP.PropsSI('P', 'T', Inputvar_Third_Itr[0], 'Q', 0, RefText))
    Pr_Sum.append(Pr_Sum[-1] + Inputvar_Third_Itr[1]);

    Tr_Sum = [];
    Tr_Sum.append(CP.PropsSI('T', 'H', ir_in_pump, 'P', Pr_Sum[-2], RefText));
    Tr_Sum.append(CP.PropsSI('T', 'H', ir_in_rgc, 'P', Pr_Sum[-1], RefText)); 

    Ir_Sum = [];
    Ir_Sum.append(ir_in_pump);
    Ir_Sum.append(ir_in_rgc);
    
    for _position in range(len(Otherpara_PressR_RG)):
        Zr_Sum.append(Zr_Sum[-1] + Otherpara_Thermo_RG[ -_position - 1][-1] * rg.lp_hx)
        Pr_Sum.append(Otherpara_PressC_RG[-_position - 1][0]);
        Tr_Sum.append(Otherpara_TempC_RG[-_position - 1][0] + 273.15);
        Ir_Sum.append(CP.PropsSI('H', 'P', Pr_Sum[-1], 'T', Tr_Sum[-1], RefText));
        Xr_Sum.append(max(0, CP.PropsSI('Q', 'P', Pr_Sum[-1], 'T', Tr_Sum[-1], RefText)));
        Xr_Di_Sum.append(0);
        Hr_Sum.append(Otherpara_Thermo_RG[-_position - 1][1]);
        Yt_Sum.append(0);
        Tw_Sum.append(Otherpara_TempC_RG[-_position - 1][1] + Otherpara_Thermo_RG[-_position - 1][0] + 273.15)
        
    Zr_Sum.append(Zr_Sum[-1])
    Pr_Sum.append(PressR_PIPE[1]);
    Ir_Sum.append(ThermoR_PIPE[1]);
    Tr_Sum.append(CP.PropsSI('T', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText));
    Xr_Sum.append(max(0, CP.PropsSI('Q', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText)));
    Xr_Di_Sum.append(0);
    Hr_Sum.append(0);
    Yt_Sum.append(0);
    Tw_Sum.append(Ts_MC[0])
    for _position in range(len(Pr_MC)):
        if _position == 0 or _position == len(Pr_MC) - 1:
            ratio = 0.5;
        else:
            ratio = 1;
        Zr_Sum.append(Zr_Sum[-1] + ratio * length_mc / nz_mc)
        Pr_Sum.append(Pr_MC[_position]);
        Ir_Sum.append(Ir_MC[_position]);
        Tr_Sum.append(CP.PropsSI('T', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText));
        Xr_Sum.append(max(0, CP.PropsSI('Q', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText)));
        Xr_Di_Sum.append(Xr_Di_MC[_position]);
        Hr_Sum.append(Hr_MC[_position]);
        Yt_Sum.append(Yt_MC[_position]);
        Tw_Sum.append(Ts_MC[_position + 1]);

    Zr_Sum.append(Zr_Sum[-1])
    Pr_Sum.append(PressR_PIPE[3]);
    Ir_Sum.append(ThermoR_PIPE[3]);
    Tr_Sum.append(CP.PropsSI('T', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText));
    Xr_Sum.append(max(0, CP.PropsSI('Q', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText)));
    Xr_Di_Sum.append(0);
    Hr_Sum.append(0);
    Yt_Sum.append(0);
    Tw_Sum.append(0);
           
    for _position in range(len(Otherpara_PressR_RG)):

        Zr_Sum.append(Zr_Sum[-1] + Otherpara_Thermo_RG[_position][-1] * rg.lp_hx)
        Pr_Sum.append(Otherpara_PressR_RG[_position][-1]);
        Ir_Sum.append(Otherpara_TempR_RG[_position + 1][-1]);
        Tr_Sum.append(CP.PropsSI('T', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText));
        Xr_Sum.append(max(0, CP.PropsSI('Q', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText)));
        Xr_Di_Sum.append(0);
        Hr_Sum.append(Otherpara_Thermo_RG[_position][2]);
        Yt_Sum.append(0);
        Tw_Sum.append(Otherpara_TempC_RG[_position + 1][1] + Otherpara_Thermo_RG[_position][0] + 273.15);

    Zc_Sum = []; Zc_Sum.append(Zr_Sum[-1]);
    Pc_Sum = []; Pc_Sum.append(Otherpara_PressC_COND[0][0]);
    Tc_Sum = []; Tc_Sum.append(Otherpara_TempC_COND[1][0] + 273.15);
    Hc_Sum = []; Hc_Sum.append(Otherpara_Thermo_COND[0][1]);

    for _position in range(len(Otherpara_PressR_COND)):

        Zr_Sum.append(Zr_Sum[-1] + Otherpara_Thermo_COND[_position][-1] * cond.lp_hx)
        Pr_Sum.append(Otherpara_PressR_COND[_position][-1]);
        Ir_Sum.append(Otherpara_TempR_COND[_position + 1][-1]);
        Tr_Sum.append(CP.PropsSI('T', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText));
        Xr_Sum.append(max(0, CP.PropsSI('Q', 'P', Pr_Sum[-1], 'H', Ir_Sum[-1], RefText)));
        Hr_Sum.append(Otherpara_Thermo_COND[_position][2]);
        Tw_Sum.append(Otherpara_TempC_COND[_position + 1][-1] + Otherpara_Thermo_COND[_position][0] + 273.15)
        Xr_Di_Sum.append(0);
        Yt_Sum.append(0);

        Zc_Sum.append(Zc_Sum[-1] + Otherpara_Thermo_COND[_position][-1] * cond.lp_hx)
        Pc_Sum.append(Otherpara_PressC_COND[_position][-1]);
        Tc_Sum.append(Otherpara_TempC_COND[_position + 1][-1] + 273.15);
        Hc_Sum.append(Otherpara_Thermo_COND[_position][1]);

        
    datar = {
            'Ref_Position': Zr_Sum,
            'Ref_Pressure': Pr_Sum,
            'Ref_Temperature': Tr_Sum,
            'Ref_Enthalpy': Ir_Sum,
            'Ref_Quality': Xr_Sum,
            'Ref_DryOut': Xr_Di_Sum,
            'Ref_Hr': Hr_Sum,
            'Ref_Yt': Yt_Sum,
            'COND_Temperature': Tw_Sum
            }

    datac = {
            'Coolant_Position': Zc_Sum,
            'Coolant_Pressure': Pc_Sum,
            'Coolant_Temperature': Tc_Sum,
            'Coolant_Hr': Hc_Sum}

    
    dataw = {
            'Wall_Temperature': Ts_MC
            }

    print(datar);
    print(datac);

    dfr = pd.DataFrame(datar);
    dfc = pd.DataFrame(datac);
    dfw = pd.DataFrame(dataw);
    with pd.ExcelWriter(RefText+'/{:.2f}gs-{:.0f}Wcm-P3(NEW-0.1).xlsx'.format(qmr_pump * 1000, qhf_base_mc / 10000), engine='openpyxl') as writer:
        dfr.round(6).to_excel(writer, sheet_name = 'Refrigerant', index = False)
        dfc.round(6).to_excel(writer, sheet_name = 'Coolant', index = False)
        dfw.round(6).to_excel(writer, sheet_name = 'MC_Wall', index = False)
    
    
##################################################################################################################################################################
##################################################################################################################################################################

