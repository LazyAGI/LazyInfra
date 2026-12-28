#pragma once

#include "planning/sealed.hpp"

namespace costmodel::columns {

// Python has already made every placement and dependency decision. A batch
// contains ten unsigned fields per row and a separate flattened parent array.
class Draft {
    struct Field {
        const char* name;
        unsigned width;
        Storage<std::byte> data{};

        Input view() { return Input(data, width); }

        void extend(Budget& budget, Id count, Id maximum) {
            unsigned target = std::max(width, width_for(maximum));
            auto old = view();
            Id bytes = product(add(old.size, count), target);
            if (target != width || bytes > data.capacity()) {
                Id capacity = std::max(bytes, add(data.capacity(), data.capacity()/4));
                auto allocation = budget.allocate("graph.grow", storage_bytes(capacity));
                Storage<std::byte> next;
                next.reserve(capacity);
                if (width != target) {
                    next.resize(bytes);
                    width = target;
                    for (Id i = 0; i < old.size; ++i) put(next, i, old[i]);
                } else {
                    next.insert(next.end(), data.begin(), data.end());
                }
                // Charge unfilled capacity too. Pages beyond the end are still
                // committed to this builder and may be reused by the next page.
                next.resize(capacity);
                auto dest = reinterpret_cast<volatile std::byte*>(next.data());
                for (Id i = bytes; i < capacity; i += 4096) dest[i] = std::byte{};
                if (capacity > bytes) dest[capacity-1] = std::byte{};
                data.swap(next);
            }
            data.resize(bytes);
        }
        void put(Storage<std::byte>& dest, Id index, Id value) const {
            auto source = reinterpret_cast<const std::byte*>(&value);
            if constexpr (std::endian::native == std::endian::big) source += sizeof(value)-width;
            std::memcpy(dest.data()+index*width, source, width);
        }
        void transfer(Fields& inputs) {
            auto column = view();
            column.transfer = &data;
            require(inputs.emplace(name, column).second, "duplicate draft field");
        }
    };

    std::array<Field, 9> columns_{{
        {"rank", 2}, {"peer", 2}, {"profile", 2}, {"persistent", 1},
        {"layer", 1}, {"wave", 1}, {"block", 1}, {"node", 2}, {"reads", 1}
    }};
    Field parents_{"parents", 4}, offset_{"offset", 4};
    bool open_ = true;

public:
    void extend(Budget& budget, Input rows, Input parents) {
        constexpr Id stride = 10;
        require(open_ && rows.size % stride == 0, "row batch");
        open_ = false;  // A failed append cannot publish a partial graph.
        std::array<Id, 9> maxima{};
        Id n = rows.size/stride;
        Id end = parents_.view().size;
        Id first = columns_.front().view().size;
        Id total = add(end, parents.size);
        require(add(first, n) <= UINT32_MAX && total <= UINT32_MAX, "D05 ordinal range");
        for (Id i = 0; i < n; ++i) {
            for (Id j = 0; j < maxima.size(); ++j)
                maxima[j] = std::max(maxima[j], rows[i*stride+j]);
        }
        if (!offset_.view().size) offset_.extend(budget, 1, 0);
        offset_.extend(budget, n, total);
        parents_.extend(budget, parents.size, UINT32_MAX);
        if (parents.size)
            std::memcpy(parents_.data.data()+end*4, parents.data, parents.size*4);
        for (Id j = 0; j < columns_.size(); ++j) {
            auto& column = columns_[j];
            column.extend(budget, n, maxima[j]);
            for (Id i = 0; i < n; ++i) column.put(column.data, first+i, rows[i*stride+j]);
        }
        for (Id i = 0; i < n; ++i) {
            end = add(end, rows[i*stride+9]);
            require(end <= total, "parent count");
            offset_.put(offset_.data, first+i+1, end);
        }
        require(end == total, "parent coverage");
        open_ = true;
    }

    std::shared_ptr<BaseRows> seal(Budget& budget, Fields& inputs,
                                   std::shared_ptr<const Annotations> details = {}) {
        require(open_, "closed row draft");
        open_ = false;
        if (!offset_.view().size) offset_.extend(budget, 1, 0);
        for (auto& column : columns_) column.transfer(inputs);
        offset_.transfer(inputs);
        parents_.transfer(inputs);
        inputs.emplace("ordered_ports", Input{});
        budget.check("graph.seal", sizeof(BaseRows));
        return std::make_shared<BaseRows>(budget, inputs, std::move(details));
    }
};

}  // namespace costmodel::columns
