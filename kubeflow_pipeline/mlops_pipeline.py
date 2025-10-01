import kfp
from kfp import dsl
from kfp.dsl import ContainerSpec

# Define your component for data processing
@dsl.container_component
def data_processing_op():
    return ContainerSpec(
        image="poojak989/my-mlops-app:latest",
        command=["python", "src/data_processing.py"],
        # You can pass arguments or input/output parameters if needed
    )

@dsl.container_component
def model_training_op():
    return ContainerSpec(
        image="poojak989/my-mlops-app:latest",
        command=["python", "src/model_training.py"],
    )

@dsl.pipeline(
    name="mlops-pipeline",
    description="My 1st Kubeflow pipeline (v2 style)"
)
def mlops_pipeline():
    dp = data_processing_op()
    mt = model_training_op().after(dp)
    # If model_training_op returns outputs, you can chain using outputs

if __name__ == "__main__":
    kfp.compiler.Compiler().compile(
        pipeline_func=mlops_pipeline,
        package_path="mlops_pipeline.yaml"
    )
