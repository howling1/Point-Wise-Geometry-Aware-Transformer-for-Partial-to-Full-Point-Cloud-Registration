## 环境安装
1.自行安装python3.8以及对应cuda版本的pytorch

2.执行命令pip install -r requirements.txt；如若不成功可逐一安装

3.执行命令python setup.py build develop

4.如若在运行代码时仍有包缺失，补充安装即可

## 运行代码
您需修改以下文件中TODO部分来适配您自己的数据：

1.geotransformer/datasets/registration/example/dataset.py：修改用于读取ground truth transformation矩阵的代码

2.experiments/example/config.py：修改"_C.data.dataset_root"变量为您的数据路径

3.experiments/example/test.py：测试时如果不需要可视化，只需要量化指标，将对应函数中的vis变量赋值为False

完成以上后即可开始训练：

1.cd experiments/example

2.python trainval.py

训练生成的日志，模型参数等保存在output/example中

测试：

1.cd experiments/example

2.python test.py --snapshot=[保存的模型参数路径] 

其中训练中每个epoch后的模型参数路径保存在output/example/snapshots中，output/example/snapshots/snapshot.pth.tar为最后一个epoch的模型参数路径



