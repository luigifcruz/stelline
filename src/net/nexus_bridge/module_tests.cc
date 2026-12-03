#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <jetstream/module_interface.hh>
#include <jetstream/registry.hh>
#include <jetstream/runtime_context_python.hh>

#include <stelline/nexus_bridge/module.hh>

#include "module_impl.hh"

using namespace Jetstream;

namespace {

std::shared_ptr<Module> BuildModule() {
    const auto implementations = Registry::ListAvailableModules("stelline_nexus_bridge");
    REQUIRE(implementations.size() == 1);

    const auto& implementation = implementations.front();
    std::shared_ptr<Module> module;
    REQUIRE(Registry::BuildModule("stelline_nexus_bridge",
                                  implementation.device,
                                  implementation.runtime,
                                  implementation.provider,
                                  module) == Result::SUCCESS);
    return module;
}

}  // namespace

TEST_CASE("Nexus bridge rejects an empty URL before creating Python",
          "[stelline][nexus_bridge][module][validation][lifecycle]") {
    auto module = BuildModule();

    Modules::NexusBridge config;
    config.url.clear();
    REQUIRE(module->create("test", config, {}) == Result::ERROR);
    REQUIRE(module->state() == Module::State::ERRORED);
    REQUIRE(module->interface()->inputs().empty());
    REQUIRE(module->interface()->outputs().empty());
    REQUIRE(module->outputs().empty());
    REQUIRE(module->taint() == Module::Taint::CLEAN);
}

TEST_CASE("Nexus bridge reloads its Python source after runtime unloading",
          "[stelline][nexus_bridge][module][python][lifecycle]") {
    const auto validation = PythonRuntimeContext::ValidateRuntimePath("");
    if (!validation.valid) {
        SKIP("Optional Python runtime is unavailable: " << validation.message);
    }

    auto module = BuildModule();
    Modules::NexusBridge config;
    config.url = "https://nexus.invalid";
    REQUIRE(module->create("nexus_reload", config, {}) == Result::SUCCESS);

    auto* runtime = module->getImpl<PythonRuntimeContext>();
    REQUIRE(runtime != nullptr);
    REQUIRE(runtime->diagnostic().healthy);
    REQUIRE(runtime->unloadCompute() == Result::SUCCESS);
    REQUIRE(runtime->loadCompute() == Result::SUCCESS);
    REQUIRE(runtime->diagnostic().healthy);

    REQUIRE(module->destroy() == Result::SUCCESS);
}

TEST_CASE("Nexus bridge escapes URLs that would otherwise inject Python",
          "[stelline][nexus_bridge][module][python][security]") {
    const auto validation = PythonRuntimeContext::ValidateRuntimePath("");
    if (!validation.valid) {
        SKIP("Optional Python runtime is unavailable: " << validation.message);
    }

    const std::vector<std::string> hostileUrls = {
        // Trailing backslash escaped the closing quote -> SyntaxError at import.
        "https://nexus.invalid/\\",
        // A double quote or a newline broke out of the generated literal.
        "https://nexus.invalid/a\"b",
        "https://nexus.invalid/a\nb",
        // Syntactically valid injection: evaluates and throws if left unescaped.
        "https://nexus.invalid/\" and (_ for _ in ()).throw(RuntimeError(\"injected\")) and \"",
        // Control characters, including a NUL byte.
        std::string{"https://nexus.invalid/"} + std::string("\0a\r\t", 4),
    };

    for (std::size_t index = 0; index < hostileUrls.size(); ++index) {
        auto module = BuildModule();
        Modules::NexusBridge config;
        config.url = hostileUrls[index];

        const auto name = "nexus_escaped_" + std::to_string(index);
        REQUIRE(module->create(name, config, {}) == Result::SUCCESS);

        auto* runtime = module->getImpl<PythonRuntimeContext>();
        REQUIRE(runtime != nullptr);
        REQUIRE(runtime->diagnostic().healthy);

        REQUIRE(module->destroy() == Result::SUCCESS);
    }
}
