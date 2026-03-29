import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionMechanism(nn.Module):
    def __init__(self, input_dim, attention_dim):
        super(AttentionMechanism, self).__init__()
        # Mạng nơ-ron nhỏ để học điểm số chú ý (Attention scores)
        self.attention_net = nn.Sequential(
            nn.Linear(input_dim, attention_dim),
            nn.Tanh(),
            nn.Linear(attention_dim, 1) # Xuất ra 1 điểm số (score) cho mỗi thành phần/bước thời gian
        )

    def forward(self, x):
        """
        x: Đầu vào có kích thước (batch_size, sequence_length, input_dim)
        """
        # 1. Tính toán điểm số (scores) cho từng thành phần
        attention_scores = self.attention_net(x) # Shape: (batch_size, sequence_length, 1)
        
        # 2. Sử dụng Softmax để chuyển điểm số thành trọng số chú ý (Attention Maps / Weights)
        # Tổng các trọng số trên toàn chuỗi bằng 1
        attention_weights = F.softmax(attention_scores, dim=1) 
        
        # 3. Nhân trọng số với biểu diễn đầu vào (Gán trọng số cho input)
        attended_features = attention_weights * x
        
        # 4. Tính Vector ngữ cảnh (Context Vector) bằng cách tổng hợp trọng lượng
        context_vector = torch.sum(attended_features, dim=1)
        
        return context_vector, attention_weights
