import torch
import torch.nn as nn

class TreeRegularizationTerm:
    @staticmethod
    def compute_tree_complexity_proxy(model):
        """
        Hàm này mô phỏng Proxy cho Average Path Length (APL) của cây quyết định.
        Trong thực tế, người ta sử dụng Surrogate Model là Decision Tree để lấy chi phí rẽ nhánh.
        Ở cài đặt mô phỏng này, ta dùng regularization L1 trên trọng số mô hình 
        để ép tính thưa thớt, giúp mô hình dễ dàng xấp xỉ bởi một DT nhỏ.
        """
        penalty = 0.0
        for name, param in model.named_parameters():
            if 'weight' in name:
                # Phạt các trọng số khác 0 (Sparsity rẽ nhánh)
                penalty += torch.sum(torch.abs(param))
        return penalty

class TreeRegularizedLoss(nn.Module):
    def __init__(self, lambda_tree=0.01):
        super(TreeRegularizedLoss, self).__init__()
        # Hàm mất mát cơ sở (vd: Cross Entropy cho bài toán phân loại)
        self.base_criterion = nn.CrossEntropyLoss()
        
        # Hệ số phạt tree regularization
        self.lambda_tree = lambda_tree

    def forward(self, logits, targets, model):
        # 1. Hàm mất mát gốc 
        base_loss = self.base_criterion(logits, targets)
        
        # 2. Số hạng phạt Tree Regularization (Regularization term: Omega)
        tree_penalty = TreeRegularizationTerm.compute_tree_complexity_proxy(model)
        
        # 3. Thay đổi Loss: Tổng hàm mất mát bao gồm hạng phạt
        total_loss = base_loss + self.lambda_tree * tree_penalty
        
        return total_loss
