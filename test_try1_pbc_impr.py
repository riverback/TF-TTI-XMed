import os
import json
import argparse
import time
import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from torch import nn
from datetime import datetime
import sklearn.metrics

from sklearn.metrics import f1_score, accuracy_score
from tqdm.auto import tqdm
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

from utils import utils
from utils import utils_torch
from utils.utils_torch import get_transforms
from dataset.att_label_dataset import AttLabelDataset
from dataset.unlabeled_image_dataset import UnlabeledImageDataset
from models.attribute_predictor import AttributePredictor
from models.linear_classifier import LinearClassifier
from models.non_linear_classifier import NonLinearClassifier, TwoLayerClassifier
from models.align_cbm import ConceptBottleneckModel
from loss_func.multi_task_loss import MultiTaskLoss

softmax = nn.Softmax(dim=1)


def setup_args():
    parser = argparse.ArgumentParser(description="WBC Aligning Concept Bottleneck Model Training")
    
    # datasets
    parser.add_argument(
        "--alpha_true",
        type=str,
        default='./dataset_txt/pbc_alpha_true_11.csv',
        help="file that define the concept importance from clinical knowledge.{2,1,0}, 2 represents the most important concept",
    )
    parser.add_argument(
        "--attribute",
        type=str,
        default="./dataset_txt/attribute.yml",
        help="attribute yaml file that defines the attribtue names and possible values",
    )
    parser.add_argument(
        "--train",
        type=str,
        default="./dataset_txt/pbc_attr_v1_train.csv",
        help="training data",
    )
    parser.add_argument(
        "--image_dir",
        default="./data/PBC/",
        help="Root directory containing image files",
    )
    parser.add_argument(
        "--val",
        type=str,
        default="./dataset_txt/pbc_attr_v1_val.csv",
        help="validation data",
    )
    parser.add_argument(
        "--image_dir_val",
        default=None,
        help="Root directory containing image files if different from train",
    )
    parser.add_argument(
        "--test",
        nargs="*",
        default=[
            "./dataset_txt/pbc_attr_v1_test.csv",
            "./dataset_txt/RaabinWBCTestA.csv",
            "./dataset_txt/scirep_test.csv",
        ],
        help="Paths to the test CSV files. Multiple paths possible.",
    )
    parser.add_argument(
        "--image_dir_test",
        nargs="*",
        default=["./data/PBC/", "./data/RaabinWBC/", "./data/scirep/"],
        help="Root directories for test images, corresponding to each test file path",
    )
    parser.add_argument(
        "--att_label_test",
        nargs="*",
        default=[True, False, False],
        help="Present of attribute annotations for test images, corresponding to each test file path",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="./dataset_txt/label.yml",
        help="yaml file of cell label dictionary",
    )
    parser.add_argument(
        "--attribute_binarized",
        type=str,
        default="./dataset_txt/attribute_binarized.yml",
        help="yaml file of  list of binarized attributes",
    )
    parser.add_argument(
        "--label_col",
        type=str,
        default="label",
        help="Column name for labels in the CSV file",
    )

    # sgd training
    parser.add_argument(
        "--batch_size", 
        type=int, 
        default=128, 
        help="batch size"
    )
    parser.add_argument(
        "--lr", 
        type=float, 
        default=0.0001,  # 0.001
        help="initial learning rate"
    )
    parser.add_argument(
        "--lr_min",
        type=float,
        default=-1,
        help="minimum learning rate to reach with cosine lr decay. -1 means no lr scheduler",
    )
    parser.add_argument(
        "--decay", 
        type=float, 
        default=0.01, 
        help="weight decay"
    )
    # args for lr scheduler
    parser.add_argument(
        '--scheduler', 
        type=str, 
        default='none', 
        choices=['cosine', 'step', "none"], 
        help='type of scheduler'
    )
    parser.add_argument(
        '--eta_min',
        type=float, 
        default=1e-6, 
        help='minimum learning rate for cosine annealing'
    )
    parser.add_argument(
        '--T_max', 
        type=int, 
        default=30, 
        help='maximum number of iterations for cosine annealing'
    )
    parser.add_argument(
        '--step_size', 
        type=int, 
        default=10, 
        help='period of learning rate decay for stepLR'
    )
    parser.add_argument(
        '--gamma', 
        type=float, 
        default=0.5, 
        help='multiplicative factor of learning rate decay'
    )
    # freeze epoch
    parser.add_argument(
        '--freeze_epoch', 
        type=int, 
        default=None, 
        help='epoch to freeze x->c networks to prevent overfitting (default: None)'
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=30,
        help="number of epochs",
    )

    # loss
    parser.add_argument(
        "--lamda", 
        type=float, 
        default=1, 
        help="influential degree of alignment loss"
    )    
    parser.add_argument(
        "--phi", 
        type=float, 
        default=1, 
        help="influential degree of attribute prediction loss"
    )  
    parser.add_argument(
        "--dropout_rate", 
        type=float, 
        default=0, 
        help="influential degree of attribute prediction loss"
    )  

    # model
    parser.add_argument(
        "--backbone", 
        default="resnet50",
        help="Choice of image encoder"
    )
    parser.add_argument(
        "--classifier", 
        default="linear", 
        help="Choice of classifer",
        choices=["linear", "nonlinear", "two_layer"],
    )
    parser.add_argument(
        "--num_hidden", 
        type=int, 
        default=128, 
        help="Number of hidden units"
    )
    parser.add_argument(
        "--layer_norm", 
        type=int, 
        default=0, 
        help="0 to disable layer_norm in classifier",
        choices=[0,1]
    )
    parser.add_argument(
        "--pretrained",
        type=str,
        default="imagenet",
        help="pretrained weight of backbone",
    )

    # loss
    parser.add_argument(
        "--label_smoothing", 
        type=float, 
        default=0.05, 
        help="label smoothing"
    )

    # computation
    parser.add_argument(
        "--seed", 
        default=1, 
        type=int, 
        help="seed. -1 means random from time."
    )
    parser.add_argument(
        "--cudnn_deterministic", 
        type=int, 
        default=1, 
        help="cudnn_deterministic"
    )
    parser.add_argument(
        "--cudnn_benchmark", 
        type=int, 
        default=0, 
        help="cudnn_benchmark"
    )
    parser.add_argument(
        "--cudnn_enabled", 
        type=int, 
        default=1, 
        help="cudnn_enabled"
    )
    parser.add_argument(
        "--workers", 
        type=int, 
        default=8, 
        help="workers for torch.utils.data.DataLoader"
    )
    parser.add_argument(
        '--multi_gpu', 
        action='store_true', 
        help='Use multiple GPUs if available'
    )

    # logging and saving
    parser.add_argument(
        "--save_dir",
        default=None,
        required=False,
        help="Hard-coded directory to save the logs. Optional.  If not specified, --saveroot --saveprefix --saveargs will be used with datetime in the dir name.",
    )
    parser.add_argument(
        "--saveroot",
        default="./experiments/default",
        help="Root directory to make the output directory",
    )
    parser.add_argument(
        "--saveprefix",
        default="pbc",
        help="prefix to append to the name of log directory",
    )
    parser.add_argument(
        "--saveargs",
        default=["seed", "backbone","lamda"],
        nargs="+",
        help="args to append to the name of log directory",
    )
    parser.add_argument(
        "--save_last_model",
        action='store_true',
        help="save last model weights or not",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="./experiments/default/pbc_seed-1_backbone-resnet50_lamda-0.0_20250211111224/model_bestval.pth",
        help="Path to the saved model file. If the file exists, the program will load the model for testing.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=2.3,
        help="Threshold for identifying noisy concepts based on standard deviation.",
    )

    parser.add_argument(
        "--csv",
        type=str,
        default="pbc-test_results.csv",
    )
    parser.add_argument(
        "--N",
        type=int,
        default=4,
        help="Number of samples to extract per class for testing.",
    )
    return parser.parse_args()


def get_test_dataloader(args, test, image_dir_test, attribute_encoders, label_encoder, att_label=True, sample_per_class=None):
    df_test = pd.read_csv(test)
    if sample_per_class is not None:
        # 按类别分组，并随机选择指定数量的样本
        df_test = df_test.groupby('label').apply(lambda x: x.sample(min(len(x), sample_per_class), random_state=12345)).reset_index(drop=True)
    if att_label:
        dataset_test = AttLabelDataset(df_test, image_dir=image_dir_test, 
                                    transform=get_transforms("test"), 
                                    attribute_encoders=attribute_encoders, 
                                    label_encoder=label_encoder['label'])
    else:
        dataset_test = UnlabeledImageDataset(df_test, image_dir=image_dir_test, 
                                transform=get_transforms("test"),  
                                label_encoder=label_encoder['label'])

    dataloader_test = DataLoader(
        dataset_test,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=8,
        persistent_workers=(8 > 0),
        pin_memory=True,
        drop_last=False,
    )
    return dataloader_test


def evaluate_test_results(dataset_name, dataloader_test, model, log, noisy_concepts, log_path, mask=False, att_label=True, save_log=True):
    """ 执行测试，并计算分类性能 """
    y_pred_all = []
    y_gt_all = []
    c_pred_all = []
    c_gt_all = []
    c_probs_all = {}


    noisy_mask_indices = []
    for k, v in noisy_concepts.items():
        noisy_mask_indices.extend(v)
    mask_indices = [x for x in noisy_mask_indices if noisy_mask_indices.count(x) > len(noisy_concepts.keys())//2]
    # mask_indices = [x for x in mask_indices if mask_indices.count(x) > 2]
    if len(mask_indices) == 0:
        print('no joint noisy concepts')
        for k, v in noisy_concepts.items():
            mask_indices.extend(v)
    mask_indices = list(set(mask_indices))
    print(f"Masking indices: {mask_indices}")

    amplification_indices = list(set(noisy_mask_indices) - set(mask_indices))


    with torch.no_grad():
        for data in dataloader_test:
            if att_label:
                images_val, c_gt, y_gt = data["image"].cuda(), data["attributes"].cuda(), data["y_label"].cuda()
                c_gt_all.append(c_gt)
            else:
                images_val, y_gt = data["image"].cuda(), data["y_label"].cuda()
                
            # 获取概念预测值和类别预测值
            c_probs_list, y_probs = model(images_val, apply_softmax=True, get_delta_y=False)

            # 转换为 NumPy 数组
            c_probs_np = torch.cat(c_probs_list, dim=1).cpu().numpy()
            y_gt_np = y_gt.cpu().numpy()

            all_indices = list(range(c_probs_np.shape[1]))
            # 如果 mask=True，则屏蔽干扰概念
            if mask:
                c_probs_np[:, mask_indices] = 0  # 将干扰概念的激活值置 0
                # c_probs_np[:, mask_indices] = c_probs_np[:, mask_indices] * 0.2 
                c_probs_np[:, amplification_indices] = c_probs_np[:, amplification_indices] * 2.0  # 放大概念激活值
            
            # 存储概念预测值
            for i in range(len(y_gt_np)):
                label = y_gt_np[i]
                if label not in c_probs_all:
                    c_probs_all[label] = []
                c_probs_all[label].append(c_probs_np[i]) 

            # 计算并存储概念标签和类别预测
            c_labels_list = [torch.argmax(c_probs, dim=1).cpu().numpy() for c_probs in c_probs_list]
            c_pred_all.append(c_labels_list)

            # 用 Mask 后的概念激活值计算类别预测
            c_probs_tensor = torch.tensor(c_probs_np).cuda()  # 确保在 GPU 上
            y_pred = model.classifier(c_probs_tensor)  # 用 Mask 后的概念预测类别
            y_pred_all.append(torch.argmax(y_pred, dim=1).cpu().numpy())  # 存储新的类别预测

            y_gt_all.append(y_gt)

        c_pred_all = [np.concatenate(x) for x in zip(*c_pred_all)]

        # 计算概念级别的 F1 和 Accuracy
        if len(c_gt_all) > 0:
            c_gt_all = torch.cat(c_gt_all, dim=0)
            c_f1_scores_list = [f1_score(true_labels.cpu().numpy(), predicted_labels, average='macro')
                                for true_labels, predicted_labels in zip(c_gt_all.t(), c_pred_all)]
            c_ave_f1_score = np.mean(c_f1_scores_list)
            c_accuracy_list = [accuracy_score(true_labels.cpu().numpy(), predicted_labels)
                               for true_labels, predicted_labels in zip(c_gt_all.t(), c_pred_all)]
            c_ave_accuracy = np.mean(c_accuracy_list)
        else:
            c_ave_f1_score, c_ave_accuracy = None, None
            

        # 计算类别级别的 F1 和 Accuracy
        y_pred_all = np.concatenate(y_pred_all, axis=0)
        y_gt_all = torch.cat(y_gt_all, dim=0)  
        y_f1_score = f1_score(y_gt_all.cpu().numpy(), y_pred_all, average="macro")
        y_accuracy = accuracy_score(y_gt_all.cpu().numpy(), y_pred_all)

        # 存储结果
        results = {
            "y_f1_score": y_f1_score,
            "y_accuracy": y_accuracy,
            "c_ave_f1_score": c_ave_f1_score,
            "c_ave_accuracy": c_ave_accuracy
        }

        # 日志存储
        if save_log:
            if not os.path.exists(os.path.dirname(log_path)):
                os.makedirs(os.path.dirname(log_path))
            with open(log_path, 'w') as file:
                json.dump(results, file, indent=4)

        return results, c_probs_all


def main(args):
    print(args)

    concept_names = [
        "cell_size: big", "cell_size: small",
        "cell_shape: irregular", "cell_shape: round",
        "nucleus_shape: irregular", "nucleus_shape: segmented-bilobed",
        "nucleus_shape: segmented-multilobed", "nucleus_shape: unsegmented-band",
        "nucleus_shape: unsegmented-indented", "nucleus_shape: unsegmented-round",
        "nuclear_cytoplasmic_ratio: high", "nuclear_cytoplasmic_ratio: low",
        "chromatin_density: densely", "chromatin_density: loosely",
        "cytoplasm_vacuole: no", "cytoplasm_vacuole: yes",
        "cytoplasm_texture: clear", "cytoplasm_texture: frosted",
        "cytoplasm_colour: blue", "cytoplasm_colour: light blue", "cytoplasm_colour: purple blue",
        "granule_type: coarse", "granule_type: nil", "granule_type: round", "granule_type: small",
        "granule_colour: nil", "granule_colour: pink", "granule_colour: purple", "granule_colour: red",
        "granularity: no", "granularity: yes"
    ]
    # 检查模型文件是否存在
    if os.path.exists(args.model_path):
        print(f"Model file found at {args.model_path}. Loading model for testing...")

        # 概念编码器
        attribute_encoders = utils.load_yaml(args.attribute)
        attribute_decoders = {k: {v: k for k, v in v.items()} for k, v in attribute_encoders.items()}
        attribute_sizes = [len(attribute_encoders[key]) for key in attribute_encoders.keys()]
        att_bin_cols = utils.load_yaml(args.attribute_binarized)
        # 标签编码器
        label_encoder = utils.load_yaml(args.label) 
        labels = list(label_encoder[args.label_col].keys())
        attribute_names = list(attribute_encoders.keys())
        
        # 定义图像编码器、概念预测器和分类器，并将它们组合成 CBM
        # setup image encoder
        image_encoder, image_encoder_output_dim = utils_torch.get_image_encoder(args.backbone, pretrained=args.pretrained)
        for param in image_encoder.parameters():
            param.requires_grad = True

        # setup attribute_predictor
        attribute_predictor = AttributePredictor(attribute_sizes, image_encoder_output_dim, image_encoder, dropout_rate=args.dropout_rate)
        
        # setup classifier
        layer_norm = False
        if args.layer_norm > 0:
            layer_norm=True
            print('Use Layer Norm for classifier')
        if args.classifier == 'linear':
            classifier = LinearClassifier(in_features=len(att_bin_cols), num_classes=len(labels))
            print('Using linear classifier!')
        elif args.classifier == 'nonlinear':
            classifier = NonLinearClassifier(in_features=len(att_bin_cols), num_classes=len(labels), num_hidden=20)
            print('Using nonlinear classifier!')    # MLP(20)
        elif args.classifier == 'two_layer':
            classifier = TwoLayerClassifier(in_features=len(att_bin_cols), num_classes=len(labels), num_hidden=args.num_hidden, layer_norm=layer_norm)
            print('Using two_layer classifier!')    # MLP(128)
            
        model = ConceptBottleneckModel(attribute_predictor=attribute_predictor, classifier=classifier)
        
        # 加载模型权重
        checkpoint = torch.load(args.model_path)
        model.load_state_dict(checkpoint['model'])  # 加载模型
        model.cuda()
        model.eval()

        # 直接进行测试
        print('Start testing ...')    

        # 定义结果文件路径
        results_csv_path = f"./test_results/{args.csv}"
        log = {}

        # 1. 计算域内验证集的概念预测值均值
        attribute_dict = attribute_encoders
        if args.image_dir_val is None:
            args.image_dir_val = args.image_dir

        df_val = pd.read_csv(args.val)
        dataset_val = AttLabelDataset(
            df_val, 
            image_dir=args.image_dir_val, 
            transform=get_transforms("test"), 
            attribute_encoders=attribute_dict, 
            label_encoder=label_encoder[args.label_col]
        )
        dataloader_val = DataLoader(
            dataset_val,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            persistent_workers=(args.workers > 0),
            pin_memory=True,
            drop_last=False,
        )
        val_concept_means = {}  # {类别: 概念均值}
        with torch.no_grad():
            for data in dataloader_val:
                images_val, c_gt, y_gt = data["image"].cuda(), data["attributes"].cuda(), data["y_label"].cuda()
                c_probs_list, _ = model(images_val, apply_softmax=True, get_delta_y=False)
                c_probs_np = torch.cat(c_probs_list, dim=1).cpu().numpy()
                y_gt_np = y_gt.cpu().numpy()

                for i in range(len(y_gt_np)):
                    label = y_gt_np[i]
                    if label not in val_concept_means:
                        val_concept_means[label] = []
                    val_concept_means[label].append(c_probs_np[i])

        # 计算每个类别的概念均值
        for label, concept_means in val_concept_means.items():
            val_concept_means[label] = np.mean(np.array(concept_means), axis=0)

        # 2. 定义 threshold_values
        threshold_values = [1.0, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0]

        # 3. 循环处理每个阈值
        for threshold in threshold_values:
            args.threshold = threshold
            print(f"Running with threshold = {threshold}")

            # 创建一个字典来存储当前模型的结果
            results_dict = {
                "Threshold": args.threshold,
                "Model": args.model_path.split("/")[-2] + f"_{threshold}",  # 提取模型名称，如 pbc_seed-1_backbone-vgg16_lamda-1
            }

            # 4. 循环处理每个域外测试集
            for i in range(1, len(args.test)):  # 跳过第一个域内测试集（PBC）
                test_csv_path = args.test[i]
                test_image_dir = args.image_dir_test[i]
                test_att_label = args.att_label_test[i]
                dataset_name = test_image_dir.split("/")[2] 

                # 5. 在域外测试集上抽取少量样本
                dataloader_test = get_test_dataloader(args, test_csv_path, test_image_dir, attribute_encoders, label_encoder, att_label=test_att_label, sample_per_class=args.N)
                
                # 6. 收集少量测试样本的概念预测值
                concept_std_per_class = {} 
                with torch.no_grad():
                    for data in dataloader_test:
                        images_val, y_gt = data["image"].cuda(), data["y_label"].cuda()
                        c_probs_list, _ = model(images_val, apply_softmax=True, get_delta_y=False)
                        c_probs_np = torch.cat(c_probs_list, dim=1).cpu().numpy()
                        y_gt_np = y_gt.cpu().numpy()

                        for j in range(len(y_gt_np)):
                            label = y_gt_np[j]
                            if label not in concept_std_per_class:
                                concept_std_per_class[label] = []
                            concept_std_per_class[label].append(c_probs_np[j])

                # 7. 计算标准差
                for label, concept_values in concept_std_per_class.items():
                    val_mean = val_concept_means[label]
                    all_values = np.vstack([val_mean] + concept_values)  # 将验证集均值和样本预测值合并
                    std_values = np.std(all_values, axis=0)  # 计算标准差
                    concept_std_per_class[label] = std_values

                # 8. 根据标准差找到 noisy_concepts
                noisy_concepts = {}
                for label, std_values in concept_std_per_class.items():
                    avg_std = np.mean(std_values)
                    noisy_indices = np.where(std_values > args.threshold * avg_std)[0]  # 找到标准差异常高的概念
                    noisy_concepts[label] = noisy_indices.tolist()
                    print(f"Class {label}: Potential noisy concepts -> {noisy_indices}")

                # 9. 第二次测试，只测试域内测试集和刚刚取了样本的域外测试集
                for test_csv_path_test, test_image_dir_test, test_att_label_test in zip(args.test, args.image_dir_test, args.att_label_test):
                    dataset_name_test = test_image_dir_test.split("/")[2] 
                    if dataset_name_test not in ["PBC", dataset_name]:  # 只测试域内测试集和当前域外测试集
                        continue

                    dataloader_test = get_test_dataloader(args, test_csv_path_test, test_image_dir_test, attribute_encoders, label_encoder, att_label=test_att_label_test)
                    
                    # 第二次测试，进行 Mask
                    results_no_mask, c_probs_all = evaluate_test_results(dataset_name_test, dataloader_test, model, log, noisy_concepts, log_path=None, mask=False, att_label=test_att_label_test, save_log=False)
                    results_with_mask, _ = evaluate_test_results(dataset_name_test, dataloader_test, model, log, noisy_concepts, log_path=None, mask=True, att_label=test_att_label_test, save_log=False)

                    print(f"================= Performance Comparison for {dataset_name_test} =================")
                    print(f"Original Class F1 Score: {results_no_mask['y_f1_score'] * 100:.2f}% → Masked Class F1 Score: {results_with_mask['y_f1_score'] * 100:.2f}%")
                    print(f"Original Class Accuracy: {results_no_mask['y_accuracy'] * 100:.2f}% → Masked Class Accuracy: {results_with_mask['y_accuracy'] * 100:.2f}%")

                    # 将结果存入字典
                    results_dict[f"{dataset_name_test} Original Class F1 Score"] = round(results_no_mask['y_f1_score'] * 100, 2)
                    results_dict[f"{dataset_name_test} Masked Class F1 Score"] = round(results_with_mask['y_f1_score'] * 100, 2)
                    results_dict[f"{dataset_name_test} Class F1 diff"] = round((results_with_mask['y_f1_score'] - results_no_mask['y_f1_score']) * 100, 2)
                    results_dict[f"{dataset_name_test} Original Class Accuracy"] = round(results_no_mask['y_accuracy'] * 100, 2)
                    results_dict[f"{dataset_name_test} Masked Class Accuracy"] = round(results_with_mask['y_accuracy'] * 100, 2)
                    results_dict[f"{dataset_name_test} Class Acc diff"] = round((results_with_mask['y_accuracy'] - results_no_mask['y_accuracy']) * 100, 2)

                    if test_att_label_test:
                        print(f"Original Concept F1 Score: {results_no_mask['c_ave_f1_score'] * 100:.2f}%")
                        print(f"Original Concept Accuracy: {results_no_mask['c_ave_accuracy'] * 100:.2f}%")
                        results_dict[f"{dataset_name_test} Concept F1 Score"] = round(results_no_mask['c_ave_f1_score'] * 100, 2)
                        results_dict[f"{dataset_name_test} Concept Accuracy"] = round(results_no_mask['c_ave_accuracy'] * 100, 2)
                    else:
                        results_dict[f"{dataset_name_test} Concept F1 Score"] = None
                        results_dict[f"{dataset_name_test} Concept Accuracy"] = None
                    
                    print("=" * 70)

                # 10. 将结果字典转换为 DataFrame
                results_df = pd.DataFrame([results_dict])

                # 检查 CSV 文件是否存在
                if os.path.exists(results_csv_path):
                    # 如果文件存在，读取原有内容并追加新结果
                    existing_df = pd.read_csv(results_csv_path)
                    updated_df = pd.concat([existing_df, results_df], ignore_index=True)
                else:
                    # 如果文件不存在，直接创建新文件
                    updated_df = results_df

                # 将更新后的 DataFrame 写入 CSV 文件
                updated_df.to_csv(results_csv_path, index=False)

                print(f"Results saved to {results_csv_path}")

        return

if __name__ == "__main__":
    since = time.time()
    args = setup_args()
    main(args) 
    time_elapsed = time.time() - since
    print("Elapsed Time {:.0f}m {:.0f}s".format(time_elapsed // 60, time_elapsed % 60))