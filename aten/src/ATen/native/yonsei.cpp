#include <cassert>
#include <optional>

#include "ATen/TensorIndexing.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/empty.h"
#include "c10/core/ScalarType.h"

std::vector<float> mv_yonsei(const std::vector<float> &weight,
                             const std::vector<float> &input,
                             const std::vector<unsigned> &channels);

namespace at {
namespace native {

Tensor mv_yonsei(const Tensor &self, const Tensor &vec,
                 const std::optional<Tensor> &channels) {
  assert(self.dim() == 2);
  assert(vec.dim() == 1);
  if (channels.has_value()) {
    assert(channels->dim() == 1);
    assert(isIntegralType(channels->scalar_type(), false));
  }

  unsigned height = self.size(0);
  unsigned width = self.size(1);

  std::vector<float> weight(height * width);
  for (unsigned i = 0; i < height; i++) {
    for (unsigned j = 0; j < width; j++) {
      weight[i * width + j] = self[i][j].item<float>();
    }
  }

  std::vector<float> input(width);
  for (unsigned j = 0; j < width; j++) {
    input[j] = vec[j].item<float>();
  }

  std::vector<unsigned> channels_vector;
  if (channels.has_value()) {
    channels_vector.resize(channels->size(0));
    for (unsigned i = 0; i < channels->size(0); i++) {
      channels_vector[i] = (unsigned)(*channels)[i].item<int>();
    }
  } else {
    channels_vector = {0};
  }

  std::vector<float> output = ::mv_yonsei(weight, input, channels_vector);

  Tensor res = empty({height}, vec.options());
  for (unsigned i = 0; i < height; i++) {
    res.index_put_({indexing::TensorIndex((int)i)}, output[i]);
  }

  return res;
}

} // namespace native
} // namespace at
