# Probabilistic Subspace Memory for Class-Incremental SAR Target Recognition

PSM is a rehearsal-free method for class-incremental recognition in synthetic aperture radar (SAR) imagery. It learns new target classes while retaining knowledge of earlier ones without replaying their training images. Changes in imaging conditions across platforms and regions can make observations of the same class look different and observations of different classes look similar. With few examples per class, this overlap makes recognition particularly difficult.

PSM represents each class with a compact predictive distribution. From frozen visual features, it estimates the main directions of variation within a class and the dispersion around them. A Bayesian memory captures uncertainty in the class mean and variance scale. Integrating over that uncertainty yields a Student’s *t* predictive density, so previously seen and newly learned classes can be scored on the same sphere using a common measure.

On the SAR-VSA benchmark, the study reports **90.60% overall recognition accuracy** and a **3.92% forgetting rate**.

## Usage

The repository provides a Python classifier for working with extracted features and a command-line runner for the fixed SAR-VSA experiment. See the [interface guide](API.md).

## License

PSM is licensed under [CC BY-NC 4.0](LICENSE). The bundled SARATR-X files carry their [upstream license](vendor/LICENSE) and [attribution](vendor/NOTICE.md).
