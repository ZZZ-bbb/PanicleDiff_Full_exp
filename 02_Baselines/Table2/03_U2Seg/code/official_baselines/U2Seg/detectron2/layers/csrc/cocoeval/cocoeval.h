                                                   
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl_bind.h>
#include <vector>

namespace py = pybind11;

namespace detectron2 {

namespace COCOeval {

                                                           
struct InstanceAnnotation {
  InstanceAnnotation(
      uint64_t id,
      double score,
      double area,
      bool is_crowd,
      bool ignore)
      : id{id}, score{score}, area{area}, is_crowd{is_crowd}, ignore{ignore} {}
  uint64_t id;
  double score = 0.;
  double area = 0.;
  bool is_crowd = false;
  bool ignore = false;
};

                                                                            
                                                                                
                                                      
struct ImageEvaluation {
                                                                             
                                
  std::vector<uint64_t> detection_matches;

                                                            
  std::vector<double> detection_scores;

                                                                                
                                     
  std::vector<bool> ground_truth_ignores;

                                                                                
                               
  std::vector<bool> detection_ignores;
};

template <class T>
using ImageCategoryInstances = std::vector<std::vector<std::vector<T>>>;

                                                                                
                                                                             
                                                                               
                                                                      
                                                                               
                                                                          
                                                                               
                                                          
                                                     
                                                                            
                                                                  
                                                                     
                                                                  
std::vector<ImageEvaluation> EvaluateImages(
    const std::vector<std::array<double, 2>>& area_ranges,                      
    int max_detections,
    const std::vector<double>& iou_thresholds,
    const ImageCategoryInstances<std::vector<double>>& image_category_ious,
    const ImageCategoryInstances<InstanceAnnotation>&
        image_category_ground_truth_instances,
    const ImageCategoryInstances<InstanceAnnotation>&
        image_category_detection_instances);

                                                                         
                                                                               
                                                                             
                                                                             
                                                           
py::dict Accumulate(
    const py::object& params,
    const std::vector<ImageEvaluation>& evalutations);

}                      
}                        
