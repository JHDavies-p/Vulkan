/*
* Vulkan Example - Timeline semaphore single-queue benchmark
*
* Runs transfer, compute and graphics workloads each frame and uses a timeline
* semaphore heavily for same-queue inter-workload synchronization.
*
* Copyright (C) 2026 by Sascha Willems - www.saschawillems.de
*
* This code is licensed under the MIT license (MIT) (http://opensource.org/licenses/MIT)
*/

#include "vulkanexamplebase.h"

#if defined(__ANDROID__)
constexpr auto PARTICLES_PER_ATTRACTOR = 3 * 1024;
#else
constexpr auto PARTICLES_PER_ATTRACTOR = 4 * 1024;
#endif

class VulkanExample : public VulkanExampleBase
{
public:
	struct Textures {
		vks::Texture2D particle;
		vks::Texture2D gradient;
	} textures{};

	struct Particle {
		glm::vec4 pos;
		glm::vec4 vel;
	};

	uint32_t numParticles{ 0 };
	vks::Buffer storageBuffer;

	struct Graphics {
		VkDescriptorSetLayout descriptorSetLayout{ VK_NULL_HANDLE };
		std::array<VkDescriptorSet, maxConcurrentFrames> descriptorSets{};
		VkPipelineLayout pipelineLayout{ VK_NULL_HANDLE };
		VkPipeline pipeline{ VK_NULL_HANDLE };
		struct UniformData {
			glm::mat4 projection;
			glm::mat4 view;
			glm::vec2 screenDim;
		} uniformData{};
		std::array<vks::Buffer, maxConcurrentFrames> uniformBuffers{};
	} graphics{};

	struct Compute {
		std::array<VkCommandBuffer, maxConcurrentFrames> commandBuffers{};
		VkDescriptorSetLayout descriptorSetLayout{ VK_NULL_HANDLE };
		std::array<VkDescriptorSet, maxConcurrentFrames> descriptorSets{};
		VkPipelineLayout pipelineLayout{ VK_NULL_HANDLE };
		VkPipeline pipelineCalculate{ VK_NULL_HANDLE };
		VkPipeline pipelineIntegrate{ VK_NULL_HANDLE };
		struct UniformData {
			float deltaT{ 0.0f };
			int32_t particleCount{ 0 };
			float gravity{ 0.002f };
			float power{ 0.75f };
			float soften{ 0.05f };
		} uniformData{};
		std::array<vks::Buffer, maxConcurrentFrames> uniformBuffers{};
	} compute{};

	struct Transfer {
		std::array<VkCommandBuffer, maxConcurrentFrames> commandBuffers{};
		vks::Buffer uploadBuffer;
		VkDeviceSize uploadBytes{ 0 };
		uint32_t uploadParticles{ 0 };
	} transfer{};

	struct TimeLineSemaphore {
		VkSemaphore handle{ VK_NULL_HANDLE };
		uint64_t value{ 0 };
	} timeLineSemaphore;

	enum class SemaphoreMode {
		Timeline,
		Binary,
	};

	struct BinarySync {
		std::array<VkSemaphore, maxConcurrentFrames> transferComplete{};
		std::array<VkSemaphore, maxConcurrentFrames> computeComplete{};
		std::array<VkFence, maxConcurrentFrames> frameFences{};
	} binarySync{};

	struct Offscreen {
		VkRenderPass renderPass{ VK_NULL_HANDLE };
		std::array<VkImage, maxConcurrentFrames> colorImages{};
		std::array<VkDeviceMemory, maxConcurrentFrames> colorMemories{};
		std::array<VkImageView, maxConcurrentFrames> colorViews{};
		std::array<VkFramebuffer, maxConcurrentFrames> framebuffers{};
	} offscreen{};

	SemaphoreMode semaphoreMode{ SemaphoreMode::Timeline };
	bool noPresentMode{ false };

	std::array<uint64_t, maxConcurrentFrames> frameDoneValues{ 0, 0 };

	VkPhysicalDeviceTimelineSemaphoreFeaturesKHR enabledTimelineSemaphoreFeaturesKHR{};
	PFN_vkWaitSemaphoresKHR fpWaitSemaphoresKHR{ VK_NULL_HANDLE };

	std::string modeSuffix() const
	{
		return semaphoreMode == SemaphoreMode::Timeline ? "_timeline" : "_binary";
	}

	void applyBenchmarkFilenameSuffix()
	{
		if (!benchmark.active || benchmark.filename.empty()) {
			return;
		}

		const std::string suffix = modeSuffix();
		if (benchmark.filename.size() >= suffix.size() && benchmark.filename.substr(benchmark.filename.size() - suffix.size()) == suffix) {
			return;
		}

		size_t extensionPos = benchmark.filename.find_last_of('.');
		if (extensionPos == std::string::npos || extensionPos == 0) {
			benchmark.filename += suffix;
		}
		else {
			benchmark.filename.insert(extensionPos, suffix);
		}
	}

	void parseSemaphoreModeFromArgs()
	{
		for (size_t i = 0; i < args.size(); ++i) {
			std::string arg = args[i];
			if (arg == "--nopresent" || arg == "--offscreenbenchmark") {
				noPresentMode = true;
			}
			if (arg == "--binarysemaphores" || arg == "--sync-binary") {
				semaphoreMode = SemaphoreMode::Binary;
			}
			else if (arg == "--timelinesemaphores" || arg == "--sync-timeline") {
				semaphoreMode = SemaphoreMode::Timeline;
			}
			else if (arg == "--sync" && (i + 1) < args.size()) {
				std::string value = args[i + 1];
				if (value == "binary") {
					semaphoreMode = SemaphoreMode::Binary;
				}
				else if (value == "timeline") {
					semaphoreMode = SemaphoreMode::Timeline;
				}
			}
		}
	}

	VulkanExample() : VulkanExampleBase()
	{
		parseSemaphoreModeFromArgs();
		title = "Semaphore benchmark (single queue)";
		camera.type = Camera::CameraType::lookat;
		camera.setPerspective(60.0f, (float)width / (float)height, 0.1f, 512.0f);
		camera.setRotation(glm::vec3(-26.0f, 75.0f, 0.0f));
		camera.setTranslation(glm::vec3(0.0f, 0.0f, -14.0f));
		camera.movementSpeed = 2.5f;
		settings.overlay = false;

		enabledInstanceExtensions.push_back(VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME);
		enabledDeviceExtensions.push_back(VK_KHR_TIMELINE_SEMAPHORE_EXTENSION_NAME);

		enabledTimelineSemaphoreFeaturesKHR.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES_KHR;
		enabledTimelineSemaphoreFeaturesKHR.timelineSemaphore = VK_TRUE;
		deviceCreatepNextChain = &enabledTimelineSemaphoreFeaturesKHR;

		std::cout << "Synchronization mode: " << (semaphoreMode == SemaphoreMode::Timeline ? "timeline" : "binary") << std::endl;
		std::cout << "Present mode: " << (noPresentMode ? "offscreen/no-present" : "swapchain/present") << std::endl;
	}

	~VulkanExample()
	{
		if (device) {
			vkDeviceWaitIdle(device);

			for (auto& framebuffer : offscreen.framebuffers) {
				if (framebuffer != VK_NULL_HANDLE) {
					vkDestroyFramebuffer(device, framebuffer, nullptr);
				}
			}
			for (auto& view : offscreen.colorViews) {
				if (view != VK_NULL_HANDLE) {
					vkDestroyImageView(device, view, nullptr);
				}
			}
			for (auto& image : offscreen.colorImages) {
				if (image != VK_NULL_HANDLE) {
					vkDestroyImage(device, image, nullptr);
				}
			}
			for (auto& memory : offscreen.colorMemories) {
				if (memory != VK_NULL_HANDLE) {
					vkFreeMemory(device, memory, nullptr);
				}
			}
			if (offscreen.renderPass != VK_NULL_HANDLE) {
				vkDestroyRenderPass(device, offscreen.renderPass, nullptr);
			}

			if (transfer.commandBuffers[0] != VK_NULL_HANDLE) {
				vkFreeCommandBuffers(device, cmdPool, static_cast<uint32_t>(transfer.commandBuffers.size()), transfer.commandBuffers.data());
			}
			if (compute.commandBuffers[0] != VK_NULL_HANDLE) {
				vkFreeCommandBuffers(device, cmdPool, static_cast<uint32_t>(compute.commandBuffers.size()), compute.commandBuffers.data());
			}

			if (timeLineSemaphore.handle != VK_NULL_HANDLE) {
				vkDestroySemaphore(device, timeLineSemaphore.handle, nullptr);
			}
			for (auto& semaphore : binarySync.transferComplete) {
				if (semaphore != VK_NULL_HANDLE) {
					vkDestroySemaphore(device, semaphore, nullptr);
				}
			}
			for (auto& semaphore : binarySync.computeComplete) {
				if (semaphore != VK_NULL_HANDLE) {
					vkDestroySemaphore(device, semaphore, nullptr);
				}
			}
			for (auto& fence : binarySync.frameFences) {
				if (fence != VK_NULL_HANDLE) {
					vkDestroyFence(device, fence, nullptr);
				}
			}

			vkDestroyPipeline(device, graphics.pipeline, nullptr);
			vkDestroyPipelineLayout(device, graphics.pipelineLayout, nullptr);
			vkDestroyDescriptorSetLayout(device, graphics.descriptorSetLayout, nullptr);
			for (auto& buffer : graphics.uniformBuffers) {
				buffer.destroy();
			}

			vkDestroyPipelineLayout(device, compute.pipelineLayout, nullptr);
			vkDestroyDescriptorSetLayout(device, compute.descriptorSetLayout, nullptr);
			vkDestroyPipeline(device, compute.pipelineCalculate, nullptr);
			vkDestroyPipeline(device, compute.pipelineIntegrate, nullptr);
			for (auto& buffer : compute.uniformBuffers) {
				buffer.destroy();
			}

			transfer.uploadBuffer.destroy();
			storageBuffer.destroy();
			textures.particle.destroy();
			textures.gradient.destroy();
		}
	}

	void loadAssets()
	{
		textures.particle.loadFromFile(getAssetPath() + "textures/particle01_rgba.ktx", VK_FORMAT_R8G8B8A8_UNORM, vulkanDevice, queue);
		textures.gradient.loadFromFile(getAssetPath() + "textures/particle_gradient_rgba.ktx", VK_FORMAT_R8G8B8A8_UNORM, vulkanDevice, queue);
	}

	void prepareStorageBuffers()
	{
		std::vector<glm::vec3> attractors = {
			glm::vec3(5.0f, 0.0f, 0.0f),
			glm::vec3(-5.0f, 0.0f, 0.0f),
			glm::vec3(0.0f, 0.0f, 5.0f),
			glm::vec3(0.0f, 0.0f, -5.0f),
			glm::vec3(0.0f, 4.0f, 0.0f),
			glm::vec3(0.0f, -8.0f, 0.0f),
		};

		numParticles = static_cast<uint32_t>(attractors.size()) * PARTICLES_PER_ATTRACTOR;
		std::vector<Particle> particleBuffer(numParticles);

		std::default_random_engine rndEngine(benchmark.active ? 0 : (unsigned)time(nullptr));
		std::normal_distribution<float> rndDist(0.0f, 1.0f);

		for (uint32_t i = 0; i < static_cast<uint32_t>(attractors.size()); i++) {
			for (uint32_t j = 0; j < PARTICLES_PER_ATTRACTOR; j++) {
				Particle& particle = particleBuffer[i * PARTICLES_PER_ATTRACTOR + j];
				if (j == 0) {
					particle.pos = glm::vec4(attractors[i] * 1.5f, 90000.0f);
					particle.vel = glm::vec4(glm::vec4(0.0f));
				}
				else {
					glm::vec3 position(attractors[i] + glm::vec3(rndDist(rndEngine), rndDist(rndEngine), rndDist(rndEngine)) * 0.75f);
					float len = glm::length(glm::normalize(position - attractors[i]));
					position.y *= 2.0f - (len * len);

					glm::vec3 angular = glm::vec3(0.5f, 1.5f, 0.5f) * (((i % 2) == 0) ? 1.0f : -1.0f);
					glm::vec3 velocity = glm::cross((position - attractors[i]), angular) + glm::vec3(rndDist(rndEngine), rndDist(rndEngine), rndDist(rndEngine) * 0.025f);

					float mass = (rndDist(rndEngine) * 0.5f + 0.5f) * 75.0f;
					particle.pos = glm::vec4(position, mass);
					particle.vel = glm::vec4(velocity, 0.0f);
				}
				particle.vel.w = (float)i * 1.0f / static_cast<uint32_t>(attractors.size());
			}
		}

		compute.uniformData.particleCount = numParticles;

		const VkDeviceSize storageBufferSize = particleBuffer.size() * sizeof(Particle);
		vks::Buffer stagingBuffer;
		vulkanDevice->createBuffer(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &stagingBuffer, storageBufferSize, particleBuffer.data());
		vulkanDevice->createBuffer(VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &storageBuffer, storageBufferSize);

		VkCommandBuffer copyCmd = vulkanDevice->createCommandBuffer(VK_COMMAND_BUFFER_LEVEL_PRIMARY, true);
		VkBufferCopy copyRegion{};
		copyRegion.size = storageBufferSize;
		vkCmdCopyBuffer(copyCmd, stagingBuffer.buffer, storageBuffer.buffer, 1, &copyRegion);
		vulkanDevice->flushCommandBuffer(copyCmd, queue, true);
		stagingBuffer.destroy();

		transfer.uploadBytes = std::min<VkDeviceSize>(storageBufferSize, 256 * 1024);
		transfer.uploadBytes = (transfer.uploadBytes / sizeof(Particle)) * sizeof(Particle);
		transfer.uploadParticles = static_cast<uint32_t>(transfer.uploadBytes / sizeof(Particle));
		vulkanDevice->createBuffer(VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &transfer.uploadBuffer, transfer.uploadBytes);
		VK_CHECK_RESULT(transfer.uploadBuffer.map());
		memcpy(transfer.uploadBuffer.mapped, particleBuffer.data(), static_cast<size_t>(transfer.uploadBytes));
	}

	void prepareDescriptorPool()
	{
		std::vector<VkDescriptorPoolSize> poolSizes = {
			vks::initializers::descriptorPoolSize(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, maxConcurrentFrames * 2),
			vks::initializers::descriptorPoolSize(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, maxConcurrentFrames),
			vks::initializers::descriptorPoolSize(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, maxConcurrentFrames * 2)
		};
		VkDescriptorPoolCreateInfo descriptorPoolInfo = vks::initializers::descriptorPoolCreateInfo(poolSizes, maxConcurrentFrames * 2);
		VK_CHECK_RESULT(vkCreateDescriptorPool(device, &descriptorPoolInfo, nullptr, &descriptorPool));
	}

	void prepareGraphics()
	{
		const VkRenderPass activeRenderPass = noPresentMode ? offscreen.renderPass : renderPass;

		std::vector<VkDescriptorSetLayoutBinding> setLayoutBindings = {
			vks::initializers::descriptorSetLayoutBinding(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT, 0),
			vks::initializers::descriptorSetLayoutBinding(VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT, 1),
			vks::initializers::descriptorSetLayoutBinding(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_VERTEX_BIT, 2),
		};
		VkDescriptorSetLayoutCreateInfo descriptorLayout = vks::initializers::descriptorSetLayoutCreateInfo(setLayoutBindings);
		VK_CHECK_RESULT(vkCreateDescriptorSetLayout(device, &descriptorLayout, nullptr, &graphics.descriptorSetLayout));

		for (auto& buffer : graphics.uniformBuffers) {
			vulkanDevice->createBuffer(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &buffer, sizeof(Graphics::UniformData));
			VK_CHECK_RESULT(buffer.map());
		}

		for (auto i = 0; i < graphics.uniformBuffers.size(); i++) {
			VkDescriptorSetAllocateInfo allocInfo = vks::initializers::descriptorSetAllocateInfo(descriptorPool, &graphics.descriptorSetLayout, 1);
			VK_CHECK_RESULT(vkAllocateDescriptorSets(device, &allocInfo, &graphics.descriptorSets[i]));
			std::vector<VkWriteDescriptorSet> writeDescriptorSets = {
			   vks::initializers::writeDescriptorSet(graphics.descriptorSets[i], VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 0, &textures.particle.descriptor),
			   vks::initializers::writeDescriptorSet(graphics.descriptorSets[i], VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, &textures.gradient.descriptor),
			   vks::initializers::writeDescriptorSet(graphics.descriptorSets[i], VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2, &graphics.uniformBuffers[i].descriptor),
			};
			vkUpdateDescriptorSets(device, static_cast<uint32_t>(writeDescriptorSets.size()), writeDescriptorSets.data(), 0, nullptr);
		}

		VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = vks::initializers::pipelineLayoutCreateInfo(&graphics.descriptorSetLayout, 1);
		VK_CHECK_RESULT(vkCreatePipelineLayout(device, &pipelineLayoutCreateInfo, nullptr, &graphics.pipelineLayout));

		VkPipelineInputAssemblyStateCreateInfo inputAssemblyState = vks::initializers::pipelineInputAssemblyStateCreateInfo(VK_PRIMITIVE_TOPOLOGY_POINT_LIST, 0, VK_FALSE);
		VkPipelineRasterizationStateCreateInfo rasterizationState = vks::initializers::pipelineRasterizationStateCreateInfo(VK_POLYGON_MODE_FILL, VK_CULL_MODE_NONE, VK_FRONT_FACE_COUNTER_CLOCKWISE, 0);
		VkPipelineColorBlendAttachmentState blendAttachmentState = vks::initializers::pipelineColorBlendAttachmentState(0xf, VK_FALSE);
		VkPipelineColorBlendStateCreateInfo colorBlendState = vks::initializers::pipelineColorBlendStateCreateInfo(1, &blendAttachmentState);
		VkPipelineDepthStencilStateCreateInfo depthStencilState = vks::initializers::pipelineDepthStencilStateCreateInfo(VK_FALSE, VK_FALSE, VK_COMPARE_OP_ALWAYS);
		VkPipelineViewportStateCreateInfo viewportState = vks::initializers::pipelineViewportStateCreateInfo(1, 1, 0);
		VkPipelineMultisampleStateCreateInfo multisampleState = vks::initializers::pipelineMultisampleStateCreateInfo(VK_SAMPLE_COUNT_1_BIT, 0);
		std::vector<VkDynamicState> dynamicStateEnables = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
		VkPipelineDynamicStateCreateInfo dynamicState = vks::initializers::pipelineDynamicStateCreateInfo(dynamicStateEnables);
		std::array<VkPipelineShaderStageCreateInfo, 2> shaderStages{};

		std::vector<VkVertexInputBindingDescription> inputBindings = {
			vks::initializers::vertexInputBindingDescription(0, sizeof(Particle), VK_VERTEX_INPUT_RATE_VERTEX)
		};
		std::vector<VkVertexInputAttributeDescription> inputAttributes = {
			vks::initializers::vertexInputAttributeDescription(0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Particle, pos)),
			vks::initializers::vertexInputAttributeDescription(0, 1, VK_FORMAT_R32G32B32A32_SFLOAT, offsetof(Particle, vel)),
		};
		VkPipelineVertexInputStateCreateInfo vertexInputState = vks::initializers::pipelineVertexInputStateCreateInfo();
		vertexInputState.vertexBindingDescriptionCount = static_cast<uint32_t>(inputBindings.size());
		vertexInputState.pVertexBindingDescriptions = inputBindings.data();
		vertexInputState.vertexAttributeDescriptionCount = static_cast<uint32_t>(inputAttributes.size());
		vertexInputState.pVertexAttributeDescriptions = inputAttributes.data();

		shaderStages[0] = loadShader(getShadersPath() + "computenbody/particle.vert.spv", VK_SHADER_STAGE_VERTEX_BIT);
		shaderStages[1] = loadShader(getShadersPath() + "computenbody/particle.frag.spv", VK_SHADER_STAGE_FRAGMENT_BIT);

		VkGraphicsPipelineCreateInfo pipelineCreateInfo = vks::initializers::pipelineCreateInfo(graphics.pipelineLayout, activeRenderPass, 0);
		pipelineCreateInfo.pVertexInputState = &vertexInputState;
		pipelineCreateInfo.pInputAssemblyState = &inputAssemblyState;
		pipelineCreateInfo.pRasterizationState = &rasterizationState;
		pipelineCreateInfo.pColorBlendState = &colorBlendState;
		pipelineCreateInfo.pMultisampleState = &multisampleState;
		pipelineCreateInfo.pViewportState = &viewportState;
		pipelineCreateInfo.pDepthStencilState = &depthStencilState;
		pipelineCreateInfo.pDynamicState = &dynamicState;
		pipelineCreateInfo.stageCount = static_cast<uint32_t>(shaderStages.size());
		pipelineCreateInfo.pStages = shaderStages.data();
		pipelineCreateInfo.renderPass = activeRenderPass;

		blendAttachmentState.colorWriteMask = 0xF;
		blendAttachmentState.blendEnable = VK_TRUE;
		blendAttachmentState.colorBlendOp = VK_BLEND_OP_ADD;
		blendAttachmentState.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
		blendAttachmentState.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
		blendAttachmentState.alphaBlendOp = VK_BLEND_OP_ADD;
		blendAttachmentState.srcAlphaBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
		blendAttachmentState.dstAlphaBlendFactor = VK_BLEND_FACTOR_DST_ALPHA;

		VK_CHECK_RESULT(vkCreateGraphicsPipelines(device, pipelineCache, 1, &pipelineCreateInfo, nullptr, &graphics.pipeline));
	}

	void prepareCompute()
	{
		for (auto& buffer : compute.uniformBuffers) {
			vulkanDevice->createBuffer(VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &buffer, sizeof(Compute::UniformData));
			VK_CHECK_RESULT(buffer.map());
		}

		std::vector<VkDescriptorSetLayoutBinding> setLayoutBindings = {
			vks::initializers::descriptorSetLayoutBinding(VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT, 0),
			vks::initializers::descriptorSetLayoutBinding(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT, 1),
		};
		VkDescriptorSetLayoutCreateInfo descriptorLayout = vks::initializers::descriptorSetLayoutCreateInfo(setLayoutBindings);
		VK_CHECK_RESULT(vkCreateDescriptorSetLayout(device, &descriptorLayout, nullptr, &compute.descriptorSetLayout));

		for (auto i = 0; i < compute.uniformBuffers.size(); i++) {
			VkDescriptorSetAllocateInfo allocInfo = vks::initializers::descriptorSetAllocateInfo(descriptorPool, &compute.descriptorSetLayout, 1);
			VK_CHECK_RESULT(vkAllocateDescriptorSets(device, &allocInfo, &compute.descriptorSets[i]));
			std::vector<VkWriteDescriptorSet> computeWriteDescriptorSets = {
				vks::initializers::writeDescriptorSet(compute.descriptorSets[i], VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0, &storageBuffer.descriptor),
				vks::initializers::writeDescriptorSet(compute.descriptorSets[i], VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, &compute.uniformBuffers[i].descriptor)
			};
			vkUpdateDescriptorSets(device, static_cast<uint32_t>(computeWriteDescriptorSets.size()), computeWriteDescriptorSets.data(), 0, nullptr);
		}

		VkPipelineLayoutCreateInfo pipelineLayoutCreateInfo = vks::initializers::pipelineLayoutCreateInfo(&compute.descriptorSetLayout, 1);
		VK_CHECK_RESULT(vkCreatePipelineLayout(device, &pipelineLayoutCreateInfo, nullptr, &compute.pipelineLayout));

		VkComputePipelineCreateInfo computePipelineCreateInfo = vks::initializers::computePipelineCreateInfo(compute.pipelineLayout, 0);
		computePipelineCreateInfo.stage = loadShader(getShadersPath() + "computenbody/particle_calculate.comp.spv", VK_SHADER_STAGE_COMPUTE_BIT);
		uint32_t sharedDataSize = std::min((uint32_t)1024, (uint32_t)(vulkanDevice->properties.limits.maxComputeSharedMemorySize / sizeof(glm::vec4)));
		VkSpecializationMapEntry specializationMapEntry = vks::initializers::specializationMapEntry(0, 0, sizeof(uint32_t));
		VkSpecializationInfo specializationInfo = vks::initializers::specializationInfo(1, &specializationMapEntry, sizeof(int32_t), &sharedDataSize);
		computePipelineCreateInfo.stage.pSpecializationInfo = &specializationInfo;
		VK_CHECK_RESULT(vkCreateComputePipelines(device, pipelineCache, 1, &computePipelineCreateInfo, nullptr, &compute.pipelineCalculate));

		computePipelineCreateInfo.stage = loadShader(getShadersPath() + "computenbody/particle_integrate.comp.spv", VK_SHADER_STAGE_COMPUTE_BIT);
		computePipelineCreateInfo.stage.pSpecializationInfo = &specializationInfo;
		VK_CHECK_RESULT(vkCreateComputePipelines(device, pipelineCache, 1, &computePipelineCreateInfo, nullptr, &compute.pipelineIntegrate));

		for (auto& cmdBuffer : compute.commandBuffers) {
			cmdBuffer = vulkanDevice->createCommandBuffer(VK_COMMAND_BUFFER_LEVEL_PRIMARY, cmdPool);
		}
		for (auto& cmdBuffer : transfer.commandBuffers) {
			cmdBuffer = vulkanDevice->createCommandBuffer(VK_COMMAND_BUFFER_LEVEL_PRIMARY, cmdPool);
		}
	}

	void updateComputeUniformBuffers()
	{
		compute.uniformData.deltaT = paused ? 0.0f : frameTimer * 0.05f;
		memcpy(compute.uniformBuffers[currentBuffer].mapped, &compute.uniformData, sizeof(Compute::UniformData));
	}

	void updateGraphicsUniformBuffers()
	{
		graphics.uniformData.projection = camera.matrices.perspective;
		graphics.uniformData.view = camera.matrices.view;
		graphics.uniformData.screenDim = glm::vec2((float)width, (float)height);
		memcpy(graphics.uniformBuffers[currentBuffer].mapped, &graphics.uniformData, sizeof(Graphics::UniformData));
	}

	void updateTransferBuffer()
	{
		Particle* uploadParticles = reinterpret_cast<Particle*>(transfer.uploadBuffer.mapped);
		const uint32_t limit = std::min<uint32_t>(transfer.uploadParticles, numParticles);
		const float jitter = 0.0001f * static_cast<float>((frameCounter % 17) + 1);
		for (uint32_t i = 0; i < limit; ++i) {
			uploadParticles[i].pos.x += jitter;
			uploadParticles[i].pos.y -= jitter * 0.5f;
		}
	}

	void prepare()
	{
		VulkanExampleBase::prepare();
		applyBenchmarkFilenameSuffix();

		if (semaphoreMode == SemaphoreMode::Timeline) {
			VkSemaphoreCreateInfo semaphoreCI{};
			semaphoreCI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
			VkSemaphoreTypeCreateInfoKHR semaphoreTypeCI{};
			semaphoreTypeCI.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO_KHR;
			semaphoreTypeCI.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE_KHR;
			semaphoreTypeCI.initialValue = timeLineSemaphore.value;
			semaphoreCI.pNext = &semaphoreTypeCI;
			VK_CHECK_RESULT(vkCreateSemaphore(device, &semaphoreCI, nullptr, &timeLineSemaphore.handle));

			fpWaitSemaphoresKHR = reinterpret_cast<PFN_vkWaitSemaphoresKHR>(vkGetDeviceProcAddr(device, "vkWaitSemaphoresKHR"));
			if (fpWaitSemaphoresKHR == VK_NULL_HANDLE) {
				vks::tools::exitFatal("vkWaitSemaphoresKHR not found", EXIT_FAILURE);
			}
		}
		else {
			VkSemaphoreCreateInfo semaphoreCI = vks::initializers::semaphoreCreateInfo();
			for (uint32_t i = 0; i < maxConcurrentFrames; ++i) {
				VK_CHECK_RESULT(vkCreateSemaphore(device, &semaphoreCI, nullptr, &binarySync.transferComplete[i]));
				VK_CHECK_RESULT(vkCreateSemaphore(device, &semaphoreCI, nullptr, &binarySync.computeComplete[i]));
			}
			VkFenceCreateInfo fenceCI = vks::initializers::fenceCreateInfo(VK_FENCE_CREATE_SIGNALED_BIT);
			for (uint32_t i = 0; i < maxConcurrentFrames; ++i) {
				VK_CHECK_RESULT(vkCreateFence(device, &fenceCI, nullptr, &binarySync.frameFences[i]));
			}
		}

		loadAssets();
		prepareDescriptorPool();
		prepareStorageBuffers();
		if (noPresentMode) {
			prepareOffscreenResources();
		}
		prepareGraphics();
		prepareCompute();
		prepared = true;
	}

	void prepareOffscreenResources()
	{
		VkAttachmentDescription attachments[2]{};
		attachments[0].format = swapChain.colorFormat;
		attachments[0].samples = VK_SAMPLE_COUNT_1_BIT;
		attachments[0].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		attachments[0].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
		attachments[0].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		attachments[0].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
		attachments[0].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		attachments[0].finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

		attachments[1].format = depthFormat;
		attachments[1].samples = VK_SAMPLE_COUNT_1_BIT;
		attachments[1].loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
		attachments[1].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
		attachments[1].stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
		attachments[1].stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
		attachments[1].initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
		attachments[1].finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

		VkAttachmentReference colorReference{};
		colorReference.attachment = 0;
		colorReference.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

		VkAttachmentReference depthReference{};
		depthReference.attachment = 1;
		depthReference.layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

		VkSubpassDescription subpassDescription{};
		subpassDescription.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
		subpassDescription.colorAttachmentCount = 1;
		subpassDescription.pColorAttachments = &colorReference;
		subpassDescription.pDepthStencilAttachment = &depthReference;

		VkSubpassDependency dependencies[2]{};
		dependencies[0].srcSubpass = VK_SUBPASS_EXTERNAL;
		dependencies[0].dstSubpass = 0;
		dependencies[0].srcStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
		dependencies[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		dependencies[0].srcAccessMask = VK_ACCESS_MEMORY_READ_BIT;
		dependencies[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
		dependencies[0].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

		dependencies[1].srcSubpass = 0;
		dependencies[1].dstSubpass = VK_SUBPASS_EXTERNAL;
		dependencies[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
		dependencies[1].dstStageMask = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
		dependencies[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
		dependencies[1].dstAccessMask = VK_ACCESS_MEMORY_READ_BIT;
		dependencies[1].dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

		VkRenderPassCreateInfo renderPassCI{};
		renderPassCI.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
		renderPassCI.attachmentCount = 2;
		renderPassCI.pAttachments = attachments;
		renderPassCI.subpassCount = 1;
		renderPassCI.pSubpasses = &subpassDescription;
		renderPassCI.dependencyCount = 2;
		renderPassCI.pDependencies = dependencies;
		VK_CHECK_RESULT(vkCreateRenderPass(device, &renderPassCI, nullptr, &offscreen.renderPass));

		for (uint32_t i = 0; i < maxConcurrentFrames; ++i) {
			VkImageCreateInfo imageCI = vks::initializers::imageCreateInfo();
			imageCI.imageType = VK_IMAGE_TYPE_2D;
			imageCI.format = swapChain.colorFormat;
			imageCI.extent = { width, height, 1 };
			imageCI.mipLevels = 1;
			imageCI.arrayLayers = 1;
			imageCI.samples = VK_SAMPLE_COUNT_1_BIT;
			imageCI.tiling = VK_IMAGE_TILING_OPTIMAL;
			imageCI.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
			imageCI.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
			VK_CHECK_RESULT(vkCreateImage(device, &imageCI, nullptr, &offscreen.colorImages[i]));

			VkMemoryRequirements memReqs;
			vkGetImageMemoryRequirements(device, offscreen.colorImages[i], &memReqs);
			VkMemoryAllocateInfo memAllocInfo = vks::initializers::memoryAllocateInfo();
			memAllocInfo.allocationSize = memReqs.size;
			memAllocInfo.memoryTypeIndex = vulkanDevice->getMemoryType(memReqs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
			VK_CHECK_RESULT(vkAllocateMemory(device, &memAllocInfo, nullptr, &offscreen.colorMemories[i]));
			VK_CHECK_RESULT(vkBindImageMemory(device, offscreen.colorImages[i], offscreen.colorMemories[i], 0));

			VkImageViewCreateInfo colorViewCI = vks::initializers::imageViewCreateInfo();
			colorViewCI.viewType = VK_IMAGE_VIEW_TYPE_2D;
			colorViewCI.format = swapChain.colorFormat;
			colorViewCI.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
			colorViewCI.image = offscreen.colorImages[i];
			VK_CHECK_RESULT(vkCreateImageView(device, &colorViewCI, nullptr, &offscreen.colorViews[i]));

			std::array<VkImageView, 2> attachmentsViews = {
				offscreen.colorViews[i],
				depthStencil.view
			};
			VkFramebufferCreateInfo framebufferCI = vks::initializers::framebufferCreateInfo();
			framebufferCI.renderPass = offscreen.renderPass;
			framebufferCI.attachmentCount = static_cast<uint32_t>(attachmentsViews.size());
			framebufferCI.pAttachments = attachmentsViews.data();
			framebufferCI.width = width;
			framebufferCI.height = height;
			framebufferCI.layers = 1;
			VK_CHECK_RESULT(vkCreateFramebuffer(device, &framebufferCI, nullptr, &offscreen.framebuffers[i]));
		}
	}

	void buildTransferCommandBuffer()
	{
		VkCommandBuffer cmdBuffer = transfer.commandBuffers[currentBuffer];
		VkCommandBufferBeginInfo cmdBufInfo = vks::initializers::commandBufferBeginInfo();
		VK_CHECK_RESULT(vkBeginCommandBuffer(cmdBuffer, &cmdBufInfo));

		VkBufferCopy copyRegion{};
		copyRegion.size = transfer.uploadBytes;
		vkCmdCopyBuffer(cmdBuffer, transfer.uploadBuffer.buffer, storageBuffer.buffer, 1, &copyRegion);

		VK_CHECK_RESULT(vkEndCommandBuffer(cmdBuffer));
	}

	void buildComputeCommandBuffer()
	{
		VkCommandBuffer cmdBuffer = compute.commandBuffers[currentBuffer];
		VkCommandBufferBeginInfo cmdBufInfo = vks::initializers::commandBufferBeginInfo();
		VK_CHECK_RESULT(vkBeginCommandBuffer(cmdBuffer, &cmdBufInfo));

		vkCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, compute.pipelineCalculate);
		vkCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, compute.pipelineLayout, 0, 1, &compute.descriptorSets[currentBuffer], 0, 0);
		vkCmdDispatch(cmdBuffer, numParticles / 256, 1, 1);

		VkBufferMemoryBarrier bufferBarrier = vks::initializers::bufferMemoryBarrier();
		bufferBarrier.buffer = storageBuffer.buffer;
		bufferBarrier.size = storageBuffer.descriptor.range;
		bufferBarrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
		bufferBarrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
		bufferBarrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		bufferBarrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;

		vkCmdPipelineBarrier(
			cmdBuffer,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
			VK_FLAGS_NONE,
			0, nullptr,
			1, &bufferBarrier,
			0, nullptr);

		vkCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_COMPUTE, compute.pipelineIntegrate);
		vkCmdDispatch(cmdBuffer, numParticles / 256, 1, 1);

		VK_CHECK_RESULT(vkEndCommandBuffer(cmdBuffer));
	}

	void buildGraphicsCommandBuffer()
	{
		VkCommandBuffer cmdBuffer = drawCmdBuffers[currentBuffer];
		VkCommandBufferBeginInfo cmdBufInfo = vks::initializers::commandBufferBeginInfo();

		VkClearValue clearValues[2]{};
		clearValues[0].color = { {0.0f, 0.0f, 0.0f, 1.0f} };
		clearValues[1].depthStencil = { 1.0f, 0 };

		VkRenderPassBeginInfo renderPassBeginInfo = vks::initializers::renderPassBeginInfo();
		renderPassBeginInfo.renderPass = noPresentMode ? offscreen.renderPass : renderPass;
		renderPassBeginInfo.renderArea.offset.x = 0;
		renderPassBeginInfo.renderArea.offset.y = 0;
		renderPassBeginInfo.renderArea.extent.width = width;
		renderPassBeginInfo.renderArea.extent.height = height;
		renderPassBeginInfo.clearValueCount = 2;
		renderPassBeginInfo.pClearValues = clearValues;
		renderPassBeginInfo.framebuffer = noPresentMode ? offscreen.framebuffers[currentBuffer] : frameBuffers[currentImageIndex];

		VK_CHECK_RESULT(vkBeginCommandBuffer(cmdBuffer, &cmdBufInfo));

		vkCmdBeginRenderPass(cmdBuffer, &renderPassBeginInfo, VK_SUBPASS_CONTENTS_INLINE);
		VkViewport viewport = vks::initializers::viewport((float)width, (float)height, 0.0f, 1.0f);
		vkCmdSetViewport(cmdBuffer, 0, 1, &viewport);
		VkRect2D scissor = vks::initializers::rect2D(width, height, 0, 0);
		vkCmdSetScissor(cmdBuffer, 0, 1, &scissor);

		vkCmdBindPipeline(cmdBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.pipeline);
		vkCmdBindDescriptorSets(cmdBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.pipelineLayout, 0, 1, &graphics.descriptorSets[currentBuffer], 0, nullptr);

		VkDeviceSize offsets[1] = { 0 };
		vkCmdBindVertexBuffers(cmdBuffer, 0, 1, &storageBuffer.buffer, offsets);
		vkCmdDraw(cmdBuffer, numParticles, 1, 0, 0);
		vkCmdEndRenderPass(cmdBuffer);

		VK_CHECK_RESULT(vkEndCommandBuffer(cmdBuffer));
	}

	void renderTimelineSemaphores()
	{
		const uint64_t requiredValue = frameDoneValues[currentBuffer];
		if (requiredValue > 0) {
			VkSemaphoreWaitInfo waitInfo{ VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO };
			waitInfo.semaphoreCount = 1;
			waitInfo.pSemaphores = &timeLineSemaphore.handle;
			waitInfo.pValues = &requiredValue;
			fpWaitSemaphoresKHR(device, &waitInfo, UINT64_MAX);
		}

		const uint64_t transferDone = timeLineSemaphore.value + 1;
		const uint64_t computeDone = timeLineSemaphore.value + 2;
		const uint64_t graphicsDone = timeLineSemaphore.value + 3;

		VkPipelineStageFlags transferWaitStage = VK_PIPELINE_STAGE_TRANSFER_BIT;
		VkTimelineSemaphoreSubmitInfoKHR transferTimelineInfo{ VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR };
		uint64_t transferWaitValue = timeLineSemaphore.value;
		uint64_t transferSignalValue = transferDone;
		transferTimelineInfo.waitSemaphoreValueCount = 1;
		transferTimelineInfo.pWaitSemaphoreValues = &transferWaitValue;
		transferTimelineInfo.signalSemaphoreValueCount = 1;
		transferTimelineInfo.pSignalSemaphoreValues = &transferSignalValue;

		VkSubmitInfo transferSubmitInfo = vks::initializers::submitInfo();
		transferSubmitInfo.pNext = &transferTimelineInfo;
		transferSubmitInfo.commandBufferCount = 1;
		transferSubmitInfo.pCommandBuffers = &transfer.commandBuffers[currentBuffer];
		transferSubmitInfo.waitSemaphoreCount = 1;
		transferSubmitInfo.pWaitSemaphores = &timeLineSemaphore.handle;
		transferSubmitInfo.pWaitDstStageMask = &transferWaitStage;
		transferSubmitInfo.signalSemaphoreCount = 1;
		transferSubmitInfo.pSignalSemaphores = &timeLineSemaphore.handle;
		VK_CHECK_RESULT(vkQueueSubmit(queue, 1, &transferSubmitInfo, VK_NULL_HANDLE));

		VkPipelineStageFlags computeWaitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
		VkTimelineSemaphoreSubmitInfoKHR computeTimelineInfo{ VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR };
		uint64_t computeWaitValue = transferDone;
		uint64_t computeSignalValue = computeDone;
		computeTimelineInfo.waitSemaphoreValueCount = 1;
		computeTimelineInfo.pWaitSemaphoreValues = &computeWaitValue;
		computeTimelineInfo.signalSemaphoreValueCount = 1;
		computeTimelineInfo.pSignalSemaphoreValues = &computeSignalValue;

		VkSubmitInfo computeSubmitInfo = vks::initializers::submitInfo();
		computeSubmitInfo.pNext = &computeTimelineInfo;
		computeSubmitInfo.commandBufferCount = 1;
		computeSubmitInfo.pCommandBuffers = &compute.commandBuffers[currentBuffer];
		computeSubmitInfo.waitSemaphoreCount = 1;
		computeSubmitInfo.pWaitSemaphores = &timeLineSemaphore.handle;
		computeSubmitInfo.pWaitDstStageMask = &computeWaitStage;
		computeSubmitInfo.signalSemaphoreCount = 1;
		computeSubmitInfo.pSignalSemaphores = &timeLineSemaphore.handle;
		VK_CHECK_RESULT(vkQueueSubmit(queue, 1, &computeSubmitInfo, VK_NULL_HANDLE));

		VkPipelineStageFlags graphicsWaitStages[2] = {
			VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
			VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
		};
		VkSemaphore graphicsWaitSemaphores[2] = {
			timeLineSemaphore.handle,
			presentCompleteSemaphores[currentBuffer]
		};
		VkSemaphore graphicsSignalSemaphores[2] = {
			timeLineSemaphore.handle,
			renderCompleteSemaphores[currentImageIndex]
		};
		uint64_t graphicsWaitValues[2] = {
			computeDone,
			0
		};
		uint64_t graphicsSignalValues[2] = {
			graphicsDone,
			0
		};
		uint32_t waitCount = noPresentMode ? 1 : 2;
		uint32_t signalCount = noPresentMode ? 1 : 2;
		VkTimelineSemaphoreSubmitInfoKHR graphicsTimelineInfo{ VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO_KHR };
		graphicsTimelineInfo.waitSemaphoreValueCount = waitCount;
		graphicsTimelineInfo.pWaitSemaphoreValues = graphicsWaitValues;
		graphicsTimelineInfo.signalSemaphoreValueCount = signalCount;
		graphicsTimelineInfo.pSignalSemaphoreValues = graphicsSignalValues;

		VkSubmitInfo graphicsSubmitInfo = vks::initializers::submitInfo();
		graphicsSubmitInfo.pNext = &graphicsTimelineInfo;
		graphicsSubmitInfo.commandBufferCount = 1;
		graphicsSubmitInfo.pCommandBuffers = &drawCmdBuffers[currentBuffer];
		graphicsSubmitInfo.waitSemaphoreCount = waitCount;
		graphicsSubmitInfo.pWaitSemaphores = graphicsWaitSemaphores;
		graphicsSubmitInfo.pWaitDstStageMask = graphicsWaitStages;
		graphicsSubmitInfo.signalSemaphoreCount = signalCount;
		graphicsSubmitInfo.pSignalSemaphores = graphicsSignalSemaphores;
		VK_CHECK_RESULT(vkQueueSubmit(queue, 1, &graphicsSubmitInfo, VK_NULL_HANDLE));

		frameDoneValues[currentBuffer] = graphicsDone;
		timeLineSemaphore.value = graphicsDone;
	}

	void renderBinarySemaphores()
	{
		VK_CHECK_RESULT(vkWaitForFences(device, 1, &binarySync.frameFences[currentBuffer], VK_TRUE, UINT64_MAX));
		VK_CHECK_RESULT(vkResetFences(device, 1, &binarySync.frameFences[currentBuffer]));

		VkSubmitInfo transferSubmitInfo = vks::initializers::submitInfo();
		transferSubmitInfo.commandBufferCount = 1;
		transferSubmitInfo.pCommandBuffers = &transfer.commandBuffers[currentBuffer];
		transferSubmitInfo.signalSemaphoreCount = 1;
		transferSubmitInfo.pSignalSemaphores = &binarySync.transferComplete[currentBuffer];
		VK_CHECK_RESULT(vkQueueSubmit(queue, 1, &transferSubmitInfo, VK_NULL_HANDLE));

		VkPipelineStageFlags computeWaitStage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
		VkSubmitInfo computeSubmitInfo = vks::initializers::submitInfo();
		computeSubmitInfo.commandBufferCount = 1;
		computeSubmitInfo.pCommandBuffers = &compute.commandBuffers[currentBuffer];
		computeSubmitInfo.waitSemaphoreCount = 1;
		computeSubmitInfo.pWaitSemaphores = &binarySync.transferComplete[currentBuffer];
		computeSubmitInfo.pWaitDstStageMask = &computeWaitStage;
		computeSubmitInfo.signalSemaphoreCount = 1;
		computeSubmitInfo.pSignalSemaphores = &binarySync.computeComplete[currentBuffer];
		VK_CHECK_RESULT(vkQueueSubmit(queue, 1, &computeSubmitInfo, VK_NULL_HANDLE));

		VkPipelineStageFlags graphicsWaitStages[2] = {
			VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
			VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT
		};
		VkSemaphore graphicsWaitSemaphores[2] = {
			binarySync.computeComplete[currentBuffer],
			presentCompleteSemaphores[currentBuffer]
		};
		VkSemaphore graphicsSignalSemaphores[1] = {
			renderCompleteSemaphores[currentImageIndex]
		};
		uint32_t waitCount = noPresentMode ? 1 : 2;
		uint32_t signalCount = noPresentMode ? 0 : 1;

		VkSubmitInfo graphicsSubmitInfo = vks::initializers::submitInfo();
		graphicsSubmitInfo.commandBufferCount = 1;
		graphicsSubmitInfo.pCommandBuffers = &drawCmdBuffers[currentBuffer];
		graphicsSubmitInfo.waitSemaphoreCount = waitCount;
		graphicsSubmitInfo.pWaitSemaphores = graphicsWaitSemaphores;
		graphicsSubmitInfo.pWaitDstStageMask = graphicsWaitStages;
		graphicsSubmitInfo.signalSemaphoreCount = signalCount;
		graphicsSubmitInfo.pSignalSemaphores = graphicsSignalSemaphores;
		VK_CHECK_RESULT(vkQueueSubmit(queue, 1, &graphicsSubmitInfo, binarySync.frameFences[currentBuffer]));
	}

	virtual void render()
	{
		if (!prepared) {
			return;
		}

		if (!noPresentMode) {
			VulkanExampleBase::prepareFrame(false);
		}

		updateTransferBuffer();
		updateComputeUniformBuffers();
		updateGraphicsUniformBuffers();
		buildTransferCommandBuffer();
		buildComputeCommandBuffer();
		buildGraphicsCommandBuffer();

		if (semaphoreMode == SemaphoreMode::Timeline) {
			renderTimelineSemaphores();
		}
		else {
			renderBinarySemaphores();
		}

		if (!noPresentMode) {
			VulkanExampleBase::submitFrame(true);
		}
		else {
			currentBuffer = (currentBuffer + 1) % maxConcurrentFrames;
		}
	}
};

VULKAN_EXAMPLE_MAIN()
