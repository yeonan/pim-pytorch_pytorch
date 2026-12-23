#include <algorithm>
#include <cassert>
#include <optional>
#include <vector>

#include "ATen/TensorIndexing.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/empty.h"
#include "c10/core/ScalarType.h"
#include "c10/util/Exception.h"

std::vector<float> mv_yonsei(const std::vector<float> &weight,
                             const std::vector<float> &input,
                             const std::vector<unsigned> &channels);

std::vector<float> add_yonsei(const std::vector<float> &a,
                              const std::vector<float> &b,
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

static std::vector<float> toFloatVector(const Tensor &t) {
  Tensor src = t.to(kCPU, kFloat).contiguous();
  const float *data = src.const_data_ptr<float>();
  return {data, data + src.numel()};
}

// PIM computes in fp16, whatever the dtype of the operands. No broadcasting.
Tensor add_yonsei(const Tensor &self, const Tensor &other,
                  const std::optional<Tensor> &channels) {
  TORCH_CHECK(self.sizes() == other.sizes(),
              "add_yonsei: operands must have the same shape, got ",
              self.sizes(), " and ", other.sizes());
  TORCH_CHECK(self.scalar_type() == other.scalar_type() &&
                  isFloatingType(self.scalar_type()),
              "add_yonsei: operands must have the same floating point dtype, "
              "got ",
              self.scalar_type(), " and ", other.scalar_type());

  std::vector<unsigned> channels_vector = {0};
  if (channels.has_value()) {
    TORCH_CHECK(channels->dim() == 1 &&
                    isIntegralType(channels->scalar_type(), false),
                "add_yonsei: channels must be a 1-D integer tensor");
    Tensor ch = channels->to(kCPU, kLong).contiguous();
    const int64_t *data = ch.const_data_ptr<int64_t>();
    channels_vector.assign(data, data + ch.numel());
  }

  std::vector<float> output =
      ::add_yonsei(toFloatVector(self), toFloatVector(other), channels_vector);

  Tensor res = empty(self.sizes(), TensorOptions(kCPU).dtype(kFloat));
  std::copy(output.begin(), output.end(), res.mutable_data_ptr<float>());
  return res.to(self.options());
}

} // namespace native
} // namespace at
