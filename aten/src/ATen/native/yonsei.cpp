#include <algorithm>
#include <cassert>
#include <optional>
#include <tuple>
#include <utility>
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

std::pair<std::vector<float>, std::vector<float>>
mv_add_yonsei(const std::vector<float> &weight, const std::vector<float> &input,
              const std::vector<float> &a, const std::vector<float> &b,
              const std::vector<unsigned> &mv_channels,
              const std::vector<unsigned> &add_channels);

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

static Tensor fromFloatVector(const std::vector<float> &data, IntArrayRef sizes,
                              const TensorOptions &options) {
  Tensor res = empty(sizes, TensorOptions(kCPU).dtype(kFloat));
  std::copy(data.begin(), data.end(), res.mutable_data_ptr<float>());
  return res.to(options);
}

static std::vector<unsigned> toChannels(const Tensor &channels, const char *op) {
  TORCH_CHECK(channels.dim() == 1 &&
                  isIntegralType(channels.scalar_type(), false),
              op, ": channels must be a 1-D integer tensor");
  Tensor ch = channels.to(kCPU, kLong).contiguous();
  const int64_t *data = ch.const_data_ptr<int64_t>();
  return {data, data + ch.numel()};
}

static void checkAddOperands(const Tensor &a, const Tensor &b, const char *op) {
  TORCH_CHECK(a.sizes() == b.sizes(), op,
              ": operands must have the same shape, got ", a.sizes(), " and ",
              b.sizes());
  TORCH_CHECK(a.scalar_type() == b.scalar_type() &&
                  isFloatingType(a.scalar_type()),
              op, ": operands must have the same floating point dtype, got ",
              a.scalar_type(), " and ", b.scalar_type());
}

// PIM computes in fp16, whatever the dtype of the operands. No broadcasting.
Tensor add_yonsei(const Tensor &self, const Tensor &other,
                  const std::optional<Tensor> &channels) {
  checkAddOperands(self, other, "add_yonsei");

  std::vector<unsigned> channels_vector = {0};
  if (channels.has_value())
    channels_vector = toChannels(*channels, "add_yonsei");

  return fromFloatVector(
      ::add_yonsei(toFloatVector(self), toFloatVector(other), channels_vector),
      self.sizes(), self.options());
}

// Returns (mat @ vec, a + b), run at the same time on disjoint sets of channels.
std::tuple<Tensor, Tensor>
mv_add_yonsei(const Tensor &mat, const Tensor &vec, const Tensor &a,
              const Tensor &b, const Tensor &mv_channels,
              const Tensor &add_channels) {
  TORCH_CHECK(mat.dim() == 2 && vec.dim() == 1 && mat.size(1) == vec.size(0),
              "mv_add_yonsei: expected a matrix and a vector of matching size, "
              "got ",
              mat.sizes(), " and ", vec.sizes());
  TORCH_CHECK(mat.scalar_type() == vec.scalar_type() &&
                  isFloatingType(mat.scalar_type()),
              "mv_add_yonsei: mat and vec must have the same floating point "
              "dtype, got ",
              mat.scalar_type(), " and ", vec.scalar_type());
  checkAddOperands(a, b, "mv_add_yonsei");

  auto [mv, sum] = ::mv_add_yonsei(
      toFloatVector(mat), toFloatVector(vec), toFloatVector(a),
      toFloatVector(b), toChannels(mv_channels, "mv_add_yonsei"),
      toChannels(add_channels, "mv_add_yonsei"));

  return {fromFloatVector(mv, {mat.size(0)}, vec.options()),
          fromFloatVector(sum, a.sizes(), a.options())};
}

} // namespace native
} // namespace at
