
import cv2
import wandb
import torch
import numpy as np
# import tools


def evaluate(model, data_loader, bert_model, criterion, IoU, metric_format, logger, args):
    model.eval()
    header = "Val: "
    wrapper_data = metric_format.log_every(data_loader, header, logger, args)
    total_its = 0
    acc_ious = 0

    # evaluation variables
    cum_I, cum_U = 0, 0
    eval_seg_iou_list = [.5, .6, .7, .8, .9]
    seg_correct = np.zeros(len(eval_seg_iou_list), dtype=np.int32)
    seg_total = 0
    mean_IoU = []
    total_loss = 0

    with torch.no_grad():
        for data in wrapper_data:
            total_its += 1
            image, target, sentences, attentions = data
            # pixels = cv2.countNonZero(target.data.numpy()[0]) / 230400.
            image, target, sentences, attentions = image.cuda(non_blocking=True),\
                                                   target.cuda(non_blocking=True),\
                                                   sentences.cuda(non_blocking=True),\
                                                   attentions.cuda(non_blocking=True)

            sentences = sentences.squeeze(1)
            attentions = attentions.squeeze(1)

            if bert_model is not None:
                last_hidden_states = bert_model(sentences, attention_mask=attentions)[0]
                embedding = last_hidden_states.permute(0, 2, 1)  # (B, 768, N_l) to make Conv1d happy
                attentions = attentions.unsqueeze(dim=-1)  # (B, N_l, 1)
                output = model(image, embedding, l_mask=attentions)
            else:
                output = model(image, sentences, l_mask=attentions)

            iou, I, U = IoU(output, target)
            loss = criterion(output, target)
            total_loss += loss.item()
            acc_ious += iou
            mean_IoU.append(iou)
            cum_I += I
            cum_U += U
            for n_eval_iou in range(len(eval_seg_iou_list)):
                eval_seg_iou = eval_seg_iou_list[n_eval_iou]
                seg_correct[n_eval_iou] += (iou >= eval_seg_iou)
            seg_total += 1
        iou = acc_ious / total_its

    mean_IoU = np.array(mean_IoU)
    mIoU = np.mean(mean_IoU)
    print('Final results:')
    print('Mean IoU is %.2f\n' % (mIoU * 100.))
    results_str = ''
    for n_eval_iou in range(len(eval_seg_iou_list)):
        results_str += '    precision@%s = %.2f\n' % \
                       (str(eval_seg_iou_list[n_eval_iou]), seg_correct[n_eval_iou] * 100. / seg_total)
    results_str += '    overall IoU = %.2f\n' % (cum_I * 100. / cum_U)
    # print(results_str)

    if args.local_rank == 0:
        wandb.log({
            "val mIoU": mIoU,
            "val oiou": cum_I * 100. / cum_U,
            "val Loss": total_loss / total_its})

    if args.local_rank == 0:
        logger.info(results_str)
    return 100 * iou, 100 * cum_I / cum_U



class SegmentationMetrics:
    """Query-mean IoU/Dice and pixel-aggregated IoU, reported in percent."""
    def __init__(self):
        self.count = 0
        self.intersection = self.union = self.iou = self.dice = 0.0
        self.correct = np.zeros(5, dtype=np.int64)

    def update(self, prediction, target):
        valid = target != 255
        foreground = (prediction == 1) & valid
        truth = (target == 1) & valid
        axes = tuple(range(1, target.ndim))
        intersections = (foreground & truth).sum(axes).cpu().tolist()
        unions = (foreground | truth).sum(axes).cpu().tolist()
        for intersection, union in zip(intersections, unions):
            iou = intersection / union if union else 1.0
            dice = 2 * intersection / (intersection + union) if union else 1.0
            self.count += 1
            self.intersection += intersection
            self.union += union
            self.iou += iou
            self.dice += dice
            self.correct += np.asarray([iou >= threshold for threshold in (.5, .6, .7, .8, .9)])

    def compute(self):
        if not self.count:
            raise ValueError("Cannot evaluate an empty split")
        return dict(queries=self.count, mIoU=100 * self.iou / self.count,
                    oIoU=100 * self.intersection / self.union if self.union else 100.0,
                    Dice=100 * self.dice / self.count,
                    **{f"Pr@{threshold:.1f}": 100 * correct / self.count
                       for threshold, correct in zip((.5, .6, .7, .8, .9), self.correct)})

