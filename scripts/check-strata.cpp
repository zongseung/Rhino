// Header-only compatibility check. No weights are copied or evaluated.
#include <iostream>
#include <filesystem>
#include "strata/artifact/gguf_reader.hpp"

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: check-strata model.gguf\n";
        return 2;
    }
    try {
        if (std::filesystem::file_size(argv[1]) > (16u << 20))
            throw std::runtime_error("use a header sample of at most 16 MiB");
        strata::GgufFile model(argv[1]);
        for (const auto *key : {"general.architecture", "deepseek4.block_count",
                                "deepseek4.expert_count", "deepseek4.expert_used_count"}) {
            if (const auto *v = model.get(key))
                std::cout << key << " " << (v->is_num() ? std::to_string(v->u) : v->s) << '\n';
        }
        std::map<std::string, unsigned> types;
        for (const auto &t : model.tensors())
            if (t.name.find("_exps.weight") != std::string::npos) ++types[t.type_name()];
        for (const auto &entry : types)
            std::cout << "expert tensors " << entry.first << " " << entry.second << '\n';
        const std::string error = strata::check_engine_architecture(model);
        if (!error.empty()) {
            std::cerr << "Strata rejected the architecture: " << error << '\n';
            return 1;
        }
        std::cout << "Strata accepted the architecture. Inference has not been tested.\n";
    } catch (const std::exception &e) {
        std::cerr << "Cannot inspect model: " << e.what() << '\n';
        return 2;
    }
}
