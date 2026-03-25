from mobileunet.UNet_MobileNet import UNet  # 这个是 Pytorch-Unet 项目里面网络结构
import torch
import onnx

# gloabl variable
# 预训练的 PyTorch 模型权重文件路径（Carvana 图像分割数据集，缩放比例 1，训练 5 个 epoch）
# model_path = "../data/liver/checkpoints/MobileNet_UNet_epoch91.pt"
model_path = "../best_models/best_model_deploy.pth"

if __name__ == "__main__":
    file_name = "mobile_unet.onnx"

    # 输入形状选择：尽量选择能被 2 整除的尺寸，因为 UNet 包含多次下采样和上采样操作
    # 参数说明：[batch_size, channels, height, width]
    # 这里设置 batch_size=1, 3 通道 RGB 图像，高 512，宽 512
    dummy_input = torch.randn(1, 3, 160, 240, device="cuda")
    # print(dummy_input.shape)
    # [1] create network
    # 创建 UNet 网络实例：3 通道输入（RGB），1 通道输出（二值分割掩码）
    model = UNet(n_channels=3, num_classes=21)
    model_dict = model.state_dict()
    model = model.cuda()
    model.eval()
    print("create U-Net model finised ...")
    # [2] 加载权重
    # 从文件中加载预训练的模型参数
    state_dict = torch.load(model_path)
    # model.load_state_dict(state_dict)
    print("load weight to model finised ...")

    # 筛除不加载的层结构：只加载当前模型中存在的层，过滤掉不匹配的层
    # 这样可以避免因模型结构差异导致的加载错误
    state_dict = {k: v for k, v in state_dict.items() if k in model_dict}
    # 更新当前网络的结构字典：将预训练参数合并到当前模型
    model_dict.update(state_dict)
    model.load_state_dict(model_dict)

    # convert torch format to onnx
    # 定义输入和输出节点的名称，便于在 ONNX 模型中识别
    input_names = ["input"]
    output_names = ["output"]
    # 执行模型导出：将 PyTorch 模型转换为 ONNX 格式
    # 参数说明：
    #   - model: 要导出的 PyTorch 模型
    #   - dummy_input: 示例输入，用于追踪计算图
    #   - file_name: 输出的 ONNX 文件名
    #   - verbose=True: 打印详细的转换信息
    #   - input_names/output_names: 指定输入输出节点名称
    torch.onnx.export(model,
                      dummy_input,
                      file_name,
                      verbose=True,
                      input_names=input_names,
                      output_names=output_names)
    print("convert torch format model to onnx ...")
    # [4] confirm the onnx file
    # 加载生成的 ONNX 文件进行检查验证
    net = onnx.load(file_name)
    # check that the IR is well formed
    # 验证 ONNX 模型的正确性，确保符合 ONNX 规范
    onnx.checker.check_model(net)
    # print a human readable representation of the graph
    # 以人类可读的方式打印网络结构图，便于查看模型的层和连接关系
    onnx.helper.printable_graph(net.graph)
