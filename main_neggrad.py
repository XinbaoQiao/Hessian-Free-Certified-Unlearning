#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
import copy
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import Subset

from models.load_datasets import load_dataset
from models.load_models import load_model
from models.test import test_img
from models.Update_retrain import train_1
from models.Update_neggrad import train_neg
from utils.options import args_parser
from utils.timing import now
from utils.checkpoints import save_model


if __name__ == "__main__":
    args = args_parser()
    dataset_train, dataset_test, args.num_classes = load_dataset(args)
    net = load_model(dataset_train[0][0].shape, args)

    # training
    acc_test = []
    loss_test = []
    lr = args.lr
    step=0
    all_indices = list(range(len(dataset_train)))
    indices_to_unlearn = random.sample(all_indices, k=args.num_forget)
    remaining_indices = list(set(all_indices) - set(indices_to_unlearn))
    forget_dataset = Subset(dataset_train, indices_to_unlearn)
    remain_dataset = Subset(dataset_train, remaining_indices)

    for iter in range(args.epochs):
        t_start = now(args.device)
        w, loss,lr,step = train_1(step,args=args, net=copy.deepcopy(net).to(args.device), dataset=dataset_train,  learning_rate=lr)
        t_end = now(args.device)

        # copy weight to net
        net.load_state_dict(w)
        # print accuracy
        net.eval()
        acc_t, loss_t = test_img(net, dataset_test, args)
         
        print(" Epoch {:3d},Testing accuracy: {:.2f},Time Elapsed:  {:.2f}s \n".format(iter, acc_t, t_end - t_start))

        acc_test.append(acc_t.item())
        loss_test.append(loss_t)
    print(" Learned {:3d},Testing accuracy: {:.2f},Time Elapsed:  {:.2f}s \n".format(iter, acc_t, t_end - t_start))


    step_neg=0
    epoch_neg = 1
    neg_lr, neg_batch = {"cifar": (5e-5, 2), "lfw": (4e-6, 1),
                         "celeba": (5e-4, 1)}.get(args.dataset, (args.lr * .1, 50))
    elapsed = 0.0
    for iter in range(epoch_neg):
        t_start = now(args.device)
        w, loss,lr,step_neg = train_neg(step_neg,args=args, net=copy.deepcopy(net).to(args.device), dataset=forget_dataset,  learning_rate=neg_lr, batch_size=neg_batch)
        t_end = now(args.device)
        elapsed += t_end - t_start
        # copy weight to net
        net.load_state_dict(w)
        # print accuracy
        net.eval()
        acc_t, loss_t = test_img(net, dataset_test, args)
         
        print(" Epoch {:3d},Testing accuracy: {:.2f},Time Elapsed:  {:.2f}s \n".format(iter, acc_t, t_end - t_start))

        acc_test.append(acc_t.item())
        loss_test.append(loss_t)
    print(f"NegGrad total update time (s): {elapsed:.8f}, testing accuracy: {acc_t:.2f}")


    # save model
    save_model(args, "NegGrad", net)

    # save acc
    rootpath3 = './log/NegGrad/ACC/'
    if not os.path.exists(rootpath3):
        os.makedirs(rootpath3)
    accfile = open(rootpath3 + 'NegGrad_accfile_model_{}_data_{}_remove_{}_epoch_{}_seed{}.dat'.
                   format(args.model,args.dataset, args.num_forget,args.epochs,args.seed), "w")
    for ac in acc_test:
        sac = str(ac)
        accfile.write(sac)
        accfile.write('\n')
    accfile.close()
    # plot acc curve
    plt.figure()
    plt.plot(range(len(acc_test)), acc_test)
    plt.ylabel('test accuracy')
    plt.savefig(rootpath3 + 'NegGrad_plot_model_{}_data_{}_remove_{}_epoch_{}_seed{}.png'.format(
        args.model,args.dataset, args.num_forget,args.epochs,args.seed))
    # save Loss
    rootpath4 = './log/NegGrad/losstest/'
    if not os.path.exists(rootpath4):
        os.makedirs(rootpath4)
    lossfile = open(rootpath4 + 'NegGrad_lossfile_model_{}_data_{}_remove_{}_epoch_{}_seed{}.dat'.
                   format(args.model,args.dataset, args.num_forget,args.epochs,args.seed), "w")
    for loss in loss_test:
        sloss = str(loss)
        lossfile.write(sloss)
        lossfile.write('\n')
    lossfile.close()
    # plot loss curve
    plt.figure()
    plt.plot(range(len(loss_test)), loss_test)
    plt.ylabel('test loss')
    plt.savefig(rootpath4 + 'NegGrad_plot_model_{}_data_{}_remove_{}_epoch_{}_seed{}.png'.format(
        args.model,args.dataset, args.num_forget,args.epochs,args.seed))


    ##### Compute loss/acc on forget
    # loss
    forget_acc_list, forget_loss_list = test_img(net, forget_dataset, args)
    rootpath = './log/NegGrad/lossforget/'
    if not os.path.exists(rootpath):
        os.makedirs(rootpath)  
    lossfile = open(rootpath + 'NegGrad_lossfile_model_{}_data_{}_remove_{}_epoch_{}_seed{}.dat'.format(
    args.model, args.dataset, args.num_forget, args.epochs, args.seed), 'w')
    lossfile.write(str(forget_loss_list))
    lossfile.close()
    # acc 
    rootpath = './log/NegGrad/accforget/'
    if not os.path.exists(rootpath):
        os.makedirs(rootpath)  
    accfile = open(rootpath + 'NegGrad_accfile_model_{}_data_{}_remove_{}_epoch_{}_seed{}.dat'.format(
    args.model, args.dataset, args.num_forget, args.epochs, args.seed), 'w')
    accfile.write(str(forget_acc_list))
    accfile.close()

    ##### Compute loss/acc on remain
    # loss
    remain_acc_list, remain_loss_list = test_img(net, remain_dataset , args)
    rootpath = './log/NegGrad/lossremain/'
    if not os.path.exists(rootpath):
        os.makedirs(rootpath)  
    lossfile = open(rootpath + 'NegGrad_lossfile_model_{}_data_{}_remove_{}_epoch_{}_seed{}.dat'.format(
    args.model, args.dataset, args.num_forget, args.epochs, args.seed), 'w')
    lossfile.write(str(remain_loss_list))
    lossfile.close()
    # acc
    rootpath = './log/NegGrad/accremain/'
    if not os.path.exists(rootpath):
        os.makedirs(rootpath)  
    accfile = open(rootpath + 'NegGrad_accfile_model_{}_data_{}_remove_{}_epoch_{}_seed{}.dat'.format(
    args.model, args.dataset, args.num_forget, args.epochs, args.seed), 'w')
    accfile.write(str(remain_acc_list))
    accfile.close()


    # # Compute loss to Evaluate_Spearman
    # _, test_loss_list = test_per_img(net, remain_dataset, args,indices_to_test=indices_to_unlearn)
    # rootpath = './log/NegGrad/lossforget/'
    # if not os.path.exists(rootpath):
    #     os.makedirs(rootpath)    
    # lossfile = open(rootpath + 'NegGrad_lossfile_model_{}_data_{}_remove_{}_epoch_{}_seed{}.dat'.format(
    # args.model, args.dataset, args.num_forget, args.epochs, args.seed), 'w')
    # for loss in test_loss_list:
    #     sloss = str(loss)
    #     lossfile.write(sloss)
    #     lossfile.write('\n')
    # lossfile.close()



    # # Compute loss to Evaluate_Spearman
    # all_indices = list(range(len(dataset_test)))
    # indices_to_test = random.sample(all_indices, k=100)
    # _, test_loss_list = test_per_img(net, dataset_test, args,indices_to_test=indices_to_test)
    # rootpath = './log/NegGrad/lossforget/'
    # if not os.path.exists(rootpath):
    #     os.makedirs(rootpath)    
    # lossfile = open(rootpath + 'NegGrad_lossfile_model_{}_data_{}_remove_{}_epoch_{}_seed{}.dat'.format(
    # args.model, args.dataset, args.num_forget, args.epochs, args.seed), 'w')
    # for loss in test_loss_list:
    #     sloss = str(loss)
    #     lossfile.write(sloss)
    #     lossfile.write('\n')
    # lossfile.close()
 


    # # Test
    # batch_idx_list_per_batch0=info[0]
    # batch_idx_list_per_batch1=info[1]
    # batch_idx_list_per_batch2=info[2]
    # batch_idx_list_per_batch3=info[3]
    # print("Forget: ",indices_to_unlearn)
    # b1=batch_idx_list_per_batch0["batch_idx_list"]
    # b2=batch_idx_list_per_batch1["batch_idx_list"]
    # b3=batch_idx_list_per_batch2["batch_idx_list"]
    # b4=batch_idx_list_per_batch3["batch_idx_list"]
    # print(b1)
    # print(b2)
    # print(b3)
    # print(b4)
    # # exist same number?
    # intersection = set(m) & set(l)
    # if intersection:
    #     print("same")
    #     print("same lenth:", len(intersection))
    # else:
    #     print("not same")
