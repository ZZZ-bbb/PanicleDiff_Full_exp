CROP_PROPORTION = 0.875


import numpy as np
import torch
import random
from PIL import Image, ImageFilter
from torchvision import transforms

random_flip = transforms.RandomHorizontalFlip()
to_tensor = transforms.ToTensor()

def center_crop(image, height, width, crop_proportion):
  pass


  shape = np.shape(np.asarray(image))
  image_height = shape[0]
  image_width = shape[1]
  crop_height, crop_width = _compute_crop_shape(
      image_height, image_width, height / width, crop_proportion)
  offset_height = ((image_height - crop_height) + 1) // 2
  offset_width = ((image_width - crop_width) + 1) // 2


  l = offset_width
  t = offset_height
  r = l + crop_width
  b = t + crop_height
  image = image.crop((l, t, r, b))

  image = image.resize((width, height), Image.BICUBIC)

  return image

def random_apply(func, p, x):
  pass

  if np.random.uniform() < p:
    return func(x)
  return x


def crop_and_resize(image, height, width):
  pass


  raise NotImplementedError()

def random_color_jitter(image, p=1.0, impl='simclrv2'):
  raise NotImplementedError()

def random_crop_with_resize(image, height, width, p=1.0):
  pass


  def _transform(image):
    image = crop_and_resize(image, height, width)
    return image
  return random_apply(_transform, p=p, x=image)

def preprocess_for_train(image,
                         height,
                         width,
                         color_distort=True,
                         crop=True,
                         flip=True,
                         impl='simclrv2'):
  pass


  if crop:
    image = random_crop_with_resize(image, height, width)
  if flip:
    image = random_flip(image)

  if color_distort:
    image = random_color_jitter(image, impl=impl)


  image = np.clip(image, 0., 1.)
  image = to_tensor(image)
  return image

def preprocess_for_eval(image, height=224, width=224, crop=True):
  pass


  if crop:
    image = center_crop(image, height, width, crop_proportion=CROP_PROPORTION)


  image = to_tensor(image)
  return image

def _compute_crop_shape(
    image_height, image_width, aspect_ratio, crop_proportion):
    pass


    image_width_float = image_width
    image_height_float = image_height

    def _requested_aspect_ratio_wider_than_image():
        crop_height = int(np.round(
            crop_proportion / aspect_ratio * image_width_float))
        crop_width = int(np.round(
            crop_proportion * image_width_float))
        return crop_height, crop_width

    def _image_wider_than_requested_aspect_ratio():
        crop_height = int(
            np.round(crop_proportion * image_height_float))
        crop_width = int(np.round(
            crop_proportion * aspect_ratio *
            image_height_float))
        return crop_height, crop_width

    if aspect_ratio > image_width_float / image_height_float:
        return _requested_aspect_ratio_wider_than_image()
    else:
        return _image_wider_than_requested_aspect_ratio()

if False:
  class GaussianBlur(object):
      pass


      def gaussian_blur(self, image, sigma):
          image = image.reshape(1, 3, 224, 224)
          radius = np.int(self.kernel_size/2)
          kernel_size = radius * 2 + 1
          x = np.arange(-radius, radius + 1)

          blur_filter = np.exp(
                -np.power(x, 2.0) / (2.0 * np.power(np.float(sigma), 2.0)))
          blur_filter /= np.sum(blur_filter)

          conv1 = torch.nn.Conv2d(3, 3, kernel_size=(kernel_size, 1), groups=3, padding=[kernel_size//2, 0], bias=False)
          conv1.weight = torch.nn.Parameter(
              torch.Tensor(np.tile(blur_filter.reshape(kernel_size, 1, 1, 1), 3).transpose([3, 2, 0, 1])))

          conv2 = torch.nn.Conv2d(3, 3, kernel_size=(1, kernel_size), groups=3, padding=[0, kernel_size//2], bias=False)
          conv2.weight = torch.nn.Parameter(
              torch.Tensor(np.tile(blur_filter.reshape(kernel_size, 1, 1, 1), 3).transpose([3, 2, 1, 0])))

          res = conv2(conv1(image))
          assert res.shape == image.shape
          return res[0]

      def __init__(self, kernel_size, p=0.5):
          self.kernel_size = kernel_size
          self.p = p

      def __call__(self, img):
          with torch.no_grad():
              assert isinstance(img, torch.Tensor)
              if np.random.uniform() < self.p:
                  return self.gaussian_blur(img, sigma=np.random.uniform(0.2, 2))
              return img

      def __repr__(self):
          return self.__class__.__name__ + '(kernel_size={0}, p={1})'.format(self.kernel_size, self.p)

class GaussianBlur(object):
    pass

    def __init__(self, sigma=[.1, 2.]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x

def get_color_distortion(s=1.0):


        color_jitter = transforms.ColorJitter(0.8*s, 0.8*s, 0.8*s, 0.2*s)
        rnd_color_jitter = transforms.RandomApply([color_jitter], p=0.8)
        rnd_gray = transforms.RandomGrayscale(p=0.2)
        color_distort = transforms.Compose([
            rnd_color_jitter,
            rnd_gray])
        return color_distort

class Clip(object):
    def __call__(self, x):
        return torch.clamp(x, 0, 1)
