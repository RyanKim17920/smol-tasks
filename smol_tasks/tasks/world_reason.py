"""
Family G: Physical & Analogical World Reasoning (Zero-Cycling 128-Item Suite).

Encapsulates and improves upon PIQA, EWoK, ARC-Easy, and Winogrande using:
  - physical_affordance : 64 unique minimal-contrastive physical/scientific pairs (= 128 unique items)
  - analogical_transfer : 128 unique relational analogies across 10 relation categories & 8 prose frames
Zero item cycling across n=128; zero MC/box/LaTeX formatting.
"""

from __future__ import annotations

import random
from typing import List, Tuple

from ..filler import weave_clues_into_narrative
from ..types import LENGTH_TIERS, TaskItem

_NAMES = [
    "Maya", "Elena", "Tomas", "Clara", "Owen", "Nadia", "Jonas", "Priya",
    "Lukas", "Hana", "Mateo", "Soren", "Amina", "Felix", "Tessa", "Darius",
    "Miriam", "Caleb", "Keiko", "Rowan", "Freya", "Gideon", "Leila", "Victor",
    "Devon", "Sonia", "Marcus", "Lin", "Samir", "Claire", "Tariq", "Nora",
]

# 64 unique minimal-contrastive pairs = 128 unique non-repeating physical reasoning items!
# (domain, setup, clause_a, gold_a, clause_b, gold_b, extra_distractors)
_PHYSICAL_PAIRS: List[Tuple[str, str, str, str, str, str, List[str]]] = [
    ("buoyancy_1", "{name} dropped two objects into a tank of water.", "The heavy iron bolt dropped to the bottom, whereas the dry cork stayed on top because cork is light enough to", " float", "The dry cork bobbed on the surface, whereas the heavy iron bolt plunged downward because iron is dense enough to", " sink", [" melt", " burn"]),
    ("conduction_1", "{name} left two spoons in a pot of simmering broth.", "After five minutes, {name} gripped the wooden handle comfortably, while the bare metal handle had grown too", " hot", "After five minutes, the bare metal handle burned on contact, while the wooden handle remained surprisingly", " cool", [" sharp", " wet"]),
    ("permeability_1", "{name} tried carrying water from the tap across the yard.", "Water poured straight through the open mesh strainer, so {name} switched to a sealed glass jug that kept every drop safely", " inside", "The sealed glass jug kept every drop inside, whereas the open mesh strainer immediately let the water", " leak", [" freeze", " glow"]),
    ("optics_1", "{name} held two panels up against the bright midday window.", "Sunlight streamed freely through the clear glass pane, while the thick oak board blocked the rays and cast a dark", " shadow", "The thick oak board blocked every ray of sun, while the clear glass pane filled the room with bright", " light", [" smoke", " frost"]),
    ("friction_1", "{name} pushed a heavy crate across two different surfaces.", "On the rough gravel driveway the crate barely moved, whereas on the smooth polished ice it began to", " slide", "On the smooth polished ice the crate glided forward, whereas on the coarse gravel it quickly came to a", " stop", [" float", " bend"]),
    ("phase_1", "{name} placed two bowls of water in very different climates.", "The bowl left outside in subzero air turned solid overnight because the freezing cold caused the water to", " freeze", "The block of ice set beside the warm radiator soon formed a puddle because the heat caused it to", " melt", [" sink", " rust"]),
    ("elasticity_1", "{name} pulled gently on a rubber band and a dry piece of chalk.", "The dry chalk snapped in two, whereas the flexible rubber band was able to", " stretch", "The rubber band lengthened smoothly without tearing, whereas the brittle chalk immediately began to", " break", [" melt", " shine"]),
    ("magnetism_1", "{name} swept a strong bar magnet across a cluttered desk.", "The plastic buttons stayed motionless on the wood, while the small steel paperclips jumped up and stuck to the", " magnet", "The steel paperclips leaped onto the bar, while the plastic buttons remained sitting on the", " desk", [" ceiling", " water"]),
    ("gravity_1", "{name} released a steel marble near the middle of a tilted ramp.", "As soon as {name} let go on the steep slope, gravity pulled the marble steadily", " down", "To return the marble from the bottom of the ramp back to the top, {name} had to roll it", " up", [" sideways", " away"]),
    ("absorption_1", "{name} knocked over a glass of juice on the counter.", "The smooth marble slab only let the juice spread wider, so {name} pressed a dry sponge over it to", " soak", "The dry sponge drank up the liquid at once, whereas the smooth glass plate only caused the juice to", " spread", [" freeze", " ignite"]),
    ("acoustics_1", "{name} stood in the corridor outside a noisy machine shop.", "When the heavy insulated door stood wide open, the roar of the saw sounded", " loud", "When the heavy insulated door was shut and latched tight, the roar of the saw became much more", " quiet", [" bright", " heavy"]),
    ("sharpness_1", "{name} tried slicing a crusty loaf with two kitchen tools.", "The flat wooden paddle merely squashed the crust, so {name} reached for a sharp steel", " knife", "The sharp blade cut cleanly through the crust, whereas the blunt wooden paddle could only", " crush", [" boil", " paint"]),
    ("evaporation_1", "{name} hung two freshly washed shirts in different places.", "The shirt hung in the warm breeze and direct sun soon became completely", " dry", "The shirt left folded inside a sealed damp basement stayed cold and", " wet", [" heavy", " brittle"]),
    ("shadow_1", "{name} tracked the flagpole shadow across the plaza from dawn to noon.", "When the sun sat low on the horizon at sunrise, the flagpole cast a shadow that was very", " long", "When the sun climbed almost directly overhead at noon, the flagpole cast a shadow that was very", " short", [" wide", " bright"]),
    ("combustion_1", "{name} placed dry kindling and wet river stones beside a spark.", "The wet stones remained untouched by the spark, while the dry pine shavings quickly began to", " burn", "The dry shavings flared into bright flames, while the cold wet river stones stayed completely", " unlit", [" float", " stretch"]),
    ("solubility_1", "{name} stirred fine table salt and clean pebbles into warm water.", "The pebbles sat unchanged at the bottom of the beaker, while the fine salt quickly began to", " dissolve", "The salt vanished into the warm water, while the hard pebbles remained solid at the", " bottom", [" surface", " steam"]),
    ("electricity_1", "{name} wired a battery to a small bulb using two different rods.", "The glass rod blocked the current completely, while the copper wire allowed electricity to", " flow", "The copper wire lit the bulb immediately, whereas the rubber strip stopped the electric current from", " flowing", [" melting", " freezing"]),
    ("pressure_1", "{name} inflated a bicycle tire and also poked a pinhole in an old tube.", "Pumping more air into the intact tire made its rubber walls feel firm and", " hard", "As air hissed out through the pinhole, the old inner tube quickly went completely", " flat", [" hot", " loud"]),
    ("inertia_1", "{name} braked suddenly while a loose parcel sat on the car seat.", "Because moving objects keep moving forward, the unstrapped parcel slid toward the", " front", "When the car accelerated sharply from a red light, passengers felt pressed back against their", " seats", [" roof", " mirrors"]),
    ("reflection_1", "{name} shone a flashlight at a polished mirror and a matte black cloth.", "The matte black cloth absorbed the beam, whereas the silvered mirror caused the light to", " bounce", "The mirror bounced the beam across the wall, whereas the dark velvet cloth seemed to", " absorb", [" freeze", " stretch"]),
    ("buoyancy_2", "{name} tested a hollow aluminum canoe and a solid lump of lead.", "Even though aluminum is metal, the air-filled canoe displaced enough water to", " float", "Because solid lead is far denser than water, the heavy lump immediately began to", " sink", [" evaporate", " shatter"]),
    ("insulation_2", "{name} poured hot coffee into a thin tin cup and a foam thermos.", "The thin tin cup lost warmth rapidly, leaving the coffee inside lukewarm and", " cold", "The insulated thermos trapped heat inside, keeping the coffee piping", " hot", [" dry", " solid"]),
    ("wind_1", "{name} released a paper airplane inside a calm hall and outside in a gale.", "Inside the still hallway the glider flew in a straight line, whereas outside the strong gust blew it off", " course", "Out in the gusty wind the glider tumbled wildly, whereas inside the calm room it glided straight and", " steady", [" heavy", " wet"]),
    ("rust_1", "{name} left an uncoated iron nail in rain and a coated one in oil.", "Exposed to water and oxygen for weeks, the bare iron nail turned orange with", " rust", "Sealed away from moisture under a layer of oil, the protected nail stayed bright and", " clean", [" soft", " hollow"]),
    ("leverage_1", "{name} tried loosening a stuck bolt with a short wrench and a long pipe.", "Because a longer handle multiplies turning force, the long wrench made the bolt much easier to", " turn", "With the tiny stubby wrench providing almost no leverage, the rusted bolt refused to", " budge", [" melt", " glow"]),
    ("tension_1", "{name} tuned a violin string by turning the wooden peg.", "Tightening the string higher raised its vibration rate, making the note sound", " higher", "Loosening the peg reduced the tension on the string, making the pitch drop", " lower", [" louder", " softer"]),
    ("boiling_1", "{name} heated a kettle of water on the burner until bubbles rose rapidly.", "As the boiling water turned into invisible vapor, thick white plumes rose from the spout as", " steam", "When {name} switched off the burner and let the kettle cool, the rapid bubbling soon began to", " stop", [" freeze", " spark"]),
    ("condensation_1", "{name} brought an ice-cold pitcher of lemonade out onto a humid porch.", "Within minutes, warm humid air chilled against the glass and covered the outside with tiny drops of", " water", "Inside the dry heated room, the warm ceramic mug stayed completely", " dry", [" icy", " dark"]),
    ("air_resistance_1", "{name} dropped a flat sheet of paper and a tightly crumpled paper ball together.", "Because the flat sheet caught far more air on the way down, it fluttered slowly while the tight ball fell", " faster", "With less air pushing against it, the crumpled ball hit the floor first while the flat sheet drifted down", " slower", [" higher", " sideways"]),
    ("buoyancy_air_1", "{name} let go of a helium balloon and a balloon filled with ordinary breath.", "Because helium is lighter than surrounding air, the helium balloon immediately began to", " rise", "Because the breath-filled balloon was slightly heavier than air, it slowly drifted", " down", [" burn", " freeze"]),
    ("viscosity_1", "{name} tilted a bottle of cold honey beside a bottle of water.", "Water rushed out in a rapid stream, whereas the thick cold honey poured very", " slowly", "Cold honey crept reluctantly down the spoon, whereas plain water flowed out", " quickly", [" upward", " loudly"]),
    ("refraction_1", "{name} placed a straight drinking straw into a clear glass of water.", "Because light bends when passing from water into air, the submerged straw appeared to", " bend", "When {name} lifted the straw completely out of the water, it once again looked perfectly", " straight", [" hollow", " dark"]),
    ("thermal_exp_1", "{name} could not twist open a tight metal lid on a glass jar.", "Running hot water over the metal lid made it expand slightly so it became easier to", " open", "Chilling the metal lid in ice water made it contract tighter, making it even harder to", " turn", [" melt", " shatter"]),
    ("capillary_1", "{name} dipped the corner of a paper towel into a shallow dish of blue dye.", "Within seconds, the porous fibers drew the blue liquid steadily", " upward", "When {name} dipped a solid plastic ruler into the same dish, the dye did not climb the", " plastic", [" ceiling", " steam"]),
    ("density_oil_1", "{name} poured olive oil and water into the same clear bottle and shook it.", "Once the bottle sat still, the lighter oil separated out and settled on", " top", "Because water is denser than olive oil, the clear water sank to the", " bottom", [" outside", " middle"]),
    ("center_mass_1", "{name} stacked heavy textbooks on the top shelf and empty boxes on the bottom.", "Putting all the weight high up made the tall bookcase unstable and likely to", " tip", "Moving the heavy textbooks down to the lowest shelf made the bookcase far more", " stable", [" bright", " loud"]),
    ("pendulum_1", "{name} pushed a playground swing gently and watched it travel back and forth.", "Without any further pushes, friction and air drag caused the swing to gradually slow", " down", "Each time {name} gave the swing another firm push at the peak, it swung even", " higher", [" colder", " darker"]),
    ("echo_1", "{name} clapped once inside a bare stone canyon and once in a carpeted closet.", "Because hard flat rock walls bounce sound waves cleanly, the canyon returned a sharp", " echo", "Because thick coats and carpets absorbed the sound waves, the closet stayed completely", " silent", [" bright", " warm"]),
    ("filtering_1", "{name} poured muddy river water through a fine paper coffee filter.", "Clear water dripped into the mug below while the coarse sand and grit stayed trapped inside the", " filter", "When {name} poured the muddy water through a wide funnel with no paper, all the grit passed straight", " through", [" upward", " away"]),
    ("battery_1", "{name} tested a flashlight whose beam had grown dim and orange.", "Putting fresh charged batteries inside immediately made the beam bright and", " strong", "Leaving the drained batteries inside overnight left the flashlight completely", " dead", [" hot", " loud"]),
    ("friction_oil_1", "{name} noticed the garden gate squeaked loudly every time it swung.", "Applying a few drops of lubricating oil to the dry hinge made the gate swing quietly and", " smoothly", "Leaving the hinge rusted and dry caused it to keep grinding and", " squeaking", [" glowing", " floating"]),
    ("melting_salt_1", "{name} sprinkled rock salt across an icy sidewalk on a winter morning.", "Because salt lowers the freezing point of water, the hard sheet of ice began to", " melt", "On the untreated half of the sidewalk where no salt fell, the slippery ice stayed frozen", " solid", [" dry", " warm"]),
    ("plant_light_1", "{name} set one potted basil plant on a sunny sill and another in a dark cupboard.", "After a week in sunlight, the window plant grew tall with leaves that were deep", " green", "Starved of light inside the closed cupboard, the second plant grew pale and", " weak", [" loud", " hard"]),
    ("sound_pitch_1", "{name} tapped a huge bronze church bell and a tiny brass desk bell.", "The tiny desk bell vibrated rapidly and produced a ringing tone that was very", " high", "The massive bronze bell vibrated much more slowly and produced a boom that was very", " low", [" dry", " bright"]),
    ("heat_color_1", "{name} parked a white van and a black sedan side by side in July sunlight.", "Because dark paint absorbs more solar radiation, the black car interior grew much", " hotter", "Because light paint reflects more sunlight away, the white van stayed noticeably", " cooler", [" heavier", " louder"]),
    ("wheel_1", "{name} moved a stack of bricks first by dragging a sled and then using a wheelbarrow.", "Because rolling wheels create far less friction than dragging, the wheelbarrow was much easier to", " push", "Scraping the flat sled across rough concrete made the heavy load far harder to", " drag", [" float", " cool"]),
    ("pulley_1", "{name} lifted a heavy bucket of mortar up to a second-story scaffold.", "Pulling downward on a rope looped over an overhead pulley raised the heavy bucket", " upward", "When {name} slowly let the rope slip back through gloved hands, the bucket lowered", " downward", [" sideways", " faster"]),
    ("oxygen_fire_1", "{name} placed a clear glass jar upside down over a lit birthday candle.", "Once the trapped flame used up all the oxygen inside the jar, the fire quickly went", " out", "When {name} lifted the glass jar away to let fresh air rush back in, a fresh match could easily light the", " wick", [" ice", " stone"]),
    ("buoyancy_salt_1", "{name} placed a fresh egg into plain tap water and then into dense brine.", "In plain tap water the egg sank to the glass floor, whereas in salty brine it began to", " float", "When {name} diluted the brine back with fresh water, the egg once again began to", " sink", [" boil", " crack"]),
    ("magnifier_1", "{name} held a convex glass lens over tiny print in an old dictionary.", "Looking through the curved lens made the tiny letters appear much", " larger", "Setting the magnifying glass back down on the desk left the printed letters looking", " small", [" loud", " cold"]),
    ("static_1", "{name} rubbed a rubber balloon briskly against a wool sweater.", "The static electric charge made nearby strands of dry hair lift up and", " cling", "After dipping the balloon in water to discharge the static, the loose hair fell flat and", " still", [" warm", " bright"]),
    ("siphon_1", "{name} ran a filled plastic hose from a high aquarium down to a floor bucket.", "Because the outlet sat lower than the tank, gravity pulled the water continuously", " down", "When {name} lifted the hose outlet above the aquarium rim, the downward flow immediately", " stopped", [" boiled", " froze"]),
    ("brittle_1", "{name} accidentally dropped a ceramic mug and a silicone cup onto tile.", "The rigid ceramic mug hit the hard floor and immediately began to", " shatter", "The soft flexible silicone cup merely bounced once without a single", " crack", [" spark", " melt"]),
    ("shadow_distance_1", "{name} moved a hand closer to a wall lamp and then farther away.", "Holding the hand right in front of the bulb made its shadow on the wall grow", " huge", "Moving the hand close to the wall and far from the bulb made its shadow shrink", " small", [" loud", " wet"]),
    ("thermometer_1", "{name} dipped a glass alcohol thermometer into boiling broth and then ice water.", "In the hot broth the red liquid expanded and climbed steadily", " up", "In the ice water the red liquid contracted and dropped rapidly", " down", [" sideways", " out"]),
    ("wind_sail_1", "{name} raised a wide canvas sail on a small dinghy during a brisk breeze.", "As the wind filled the wide canvas sheet, it pushed the little boat steadily", " forward", "When {name} lowered the sail flat onto the deck, the boat gradually slowed to a", " stop", [" climb", " boil"]),
    ("soil_drain_1", "{name} poured a pitcher of water onto loose gravel and onto packed clay.", "Water disappeared quickly between the coarse stones because gravel lets liquid", " drain", "On the dense packed clay, the water could not soak in and instead formed a", " puddle", [" flame", " breeze"]),
    ("echo_distance_1", "{name} watched a distant fireworks burst across the wide lake.", "Because light travels far faster than sound, {name} saw the bright flash before hearing the", " boom", "Standing right beside a popping balloon only inches away, the flash and sound arrived almost", " together", [" cold", " slow"]),
    ("spring_1", "{name} pressed a coiled steel spring flat between two wooden blocks.", "As soon as {name} let go of the top block, the compressed spring snapped back", " open", "To squeeze the stiff steel coils flat again, {name} had to press firmly", " down", [" sideways", " cold"]),
    ("prism_1", "{name} aimed a narrow beam of white sunlight through a triangular glass prism.", "Because different wavelengths bend at slightly different angles, the prism split the beam into a", " rainbow", "Passing the beam through a flat windowpane instead kept the sunlight plain and", " white", [" silent", " heavy"]),
    ("evap_cool_1", "{name} stepped out of a swimming pool into a dry afternoon breeze.", "As water evaporated rapidly off the skin, it drew away heat and made {name} feel", " cold", "Wrapping up immediately in a thick dry towel stopped the breeze and kept {name} feeling", " warm", [" heavy", " loud"]),
    ("gear_1", "{name} meshed two toothed gears together on a wooden test board.", "When {name} turned the left gear clockwise, its interlocking teeth forced the right gear to spin", " counterclockwise", "When {name} pulled the two gears apart so their teeth no longer touched, turning the left gear left the right gear", " still", [" hot", " wet"]),
    ("lever_fulcrum_1", "{name} balanced a wooden plank across a log like a seesaw.", "When a heavy rock sat on the left end, the empty right end tilted high", " up", "When {name} placed an even heavier boulder on the right end, the right end dropped", " down", [" sideways", " flat"]),
    ("frost_1", "{name} parked a bicycle outdoors on a clear, subzero autumn night.", "By sunrise, water vapor in the freezing air had coated the metal frame in white", " frost", "Inside the heated entryway, the indoor bicycle stayed clean and completely", " dry", [" loud", " heavy"]),
]


def gen_physical_affordance(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    """
    Zero-cycling minimal-contrastive physical & scientific causality (128 unique items).
    """
    rng = random.Random(seed + 1717 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    for i in range(n_items):
        name = rng.choice(_NAMES)
        dom, setup, ca, ga, cb, gb, extras = _PHYSICAL_PAIRS[(i // 2) % len(_PHYSICAL_PAIRS)]
        side_b = (i % 2 == 1)

        opening = setup.format(name=name)
        if not side_b:
            closing = ca.format(name=name)
            gold, other = ga, gb
        else:
            closing = cb.format(name=name)
            gold, other = gb, ga

        dists = []
        if other != gold:
            dists.append(other)
        for ex in extras:
            if ex != gold and ex not in dists:
                dists.append(ex)
        for fb in (" freeze", " melt", " sink", " float", " dry", " wet", " loud", " quiet"):
            if len(dists) >= 3:
                break
            if fb != gold and fb not in dists:
                dists.append(fb)

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=[],
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[name, gold.strip(), *(d.strip() for d in dists)],
        )
        items.append(
            TaskItem(
                task_name="physical_affordance",
                family="world",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=gold,
                distractors=dists[:3],
                metadata={"domain": dom, "side": "b" if side_b else "a"},
            )
        )
    return items


# 128 unique analogies across 10 relation types (zero cycling across n=128!)
_ANALOGY_ITEMS = [
    # 1. Tool -> Purpose / Target (16)
    ("tool", "a rudder steers a ship", "a bridle guides a", " horse", [" harbor", " wagon", " river"]),
    ("tool", "a compass shows direction", "a thermometer measures", " temperature", [" distance", " weight", " speed"]),
    ("tool", "a telescope brings distant stars closer", "a microscope reveals tiny", " cells", [" planets", " clouds", " mountains"]),
    ("tool", "an anchor holds a boat in place", "a brake brings a cart to a", " stop", [" climb", " turn", " race"]),
    ("tool", "scissors cut paper", "a saw cuts", " wood", [" water", " wind", " smoke"]),
    ("tool", "a broom sweeps dust", "a mop cleans", " spills", [" roofs", " clouds", " bells"]),
    ("tool", "a hammer drives a nail", "a screwdriver turns a", " screw", [" rope", " brick", " lens"]),
    ("tool", "a scale measures weight", "a clock measures", " time", [" heat", " depth", " light"]),
    ("tool", "a needle sews cloth", "a brush applies", " paint", [" gravel", " glass", " steel"]),
    ("tool", "a wrench tightens a bolt", "a key turns a", " lock", [" wheel", " sail", " chimney"]),
    ("tool", "a shovel digs soil", "an oar pushes", " water", [" stone", " smoke", " timber"]),
    ("tool", "a stethoscope listens to a heartbeat", "a barometer measures air", " pressure", [" color", " taste", " music"]),
    ("tool", "a strainer separates pasta from water", "a sieve separates flour from", " lumps", [" light", " wind", " frost"]),
    ("tool", "an eraser removes pencil marks", "soap removes", " dirt", [" glass", " iron", " noise"]),
    ("tool", "a ladle scoops soup", "tongs grip", " ice", [" mist", " sound", " shade"]),
    ("tool", "a tripod steadies a camera", "an easel supports a", " canvas", [" river", " ladder", " kettle"]),
    # 2. Part -> Whole (16)
    ("part", "a petal belongs to a flower", "a scale belongs to a", " fish", [" tree", " stone", " cloud"]),
    ("part", "a chapter is part of a book", "an act is part of a", " play", [" song", " bridge", " painting"]),
    ("part", "a rung is part of a ladder", "a step is part of a", " staircase", [" window", " doorway", " roof"]),
    ("part", "a spoke belongs to a wheel", "a tooth belongs to a", " gear", [" rope", " sail", " brick"]),
    ("part", "a branch grows on a tree", "a fin grows on a", " shark", [" barn", " violin", " mountain"]),
    ("part", "a key is part of a piano", "a string is part of a", " violin", [" drum", " bell", " whistle"]),
    ("part", "a stanza is part of a poem", "a verse is part of a", " song", [" statue", " highway", " tunnel"]),
    ("part", "a blade is part of a knife", "a bristle is part of a", " brush", [" hammer", " bucket", " lantern"]),
    ("part", "a wing belongs to a bird", "a flipper belongs to a", " seal", [" deer", " spider", " horse"]),
    ("part", "a brick is part of a wall", "a tile is part of a", " roof", [" river", " forest", " meadow"]),
    ("part", "a lens is part of a camera", "a dial is part of a", " watch", [" pillow", " blanket", " carpet"]),
    ("part", "a crust covers a pie", "a shell covers a", " turtle", [" cloud", " candle", " river"]),
    ("part", "a sleeve is part of a shirt", "a brim is part of a", " hat", [" shoe", " belt", " scarf"]),
    ("part", "a kernel is inside corn", "a pit is inside a", " peach", [" loaf", " brick", " cloud"]),
    ("part", "a cabin is part of a ship", "a cockpit is part of a", " plane", [" bicycle", " bridge", " wagon"]),
    ("part", "a wick sits inside a candle", "a filament sits inside a", " bulb", [" bucket", " pillow", " barrel"]),
    # 3. Worker -> Craft / Workplace (16)
    ("craft", "a baker works beside an oven", "a blacksmith works beside a", " forge", [" loom", " dock", " library"]),
    ("craft", "a sculptor shapes marble", "a potter shapes", " clay", [" iron", " glass", " timber"]),
    ("craft", "a sailor navigates the sea", "a pilot navigates the", " sky", [" forest", " canyon", " tunnel"]),
    ("craft", "an author writes novels", "a composer writes", " music", [" maps", " bridges", " laws"]),
    ("craft", "a carpenter builds with wood", "a mason builds with", " stone", [" silk", " ink", " wool"]),
    ("craft", "a chef cooks in a kitchen", "a chemist works in a", " laboratory", [" theater", " stadium", " bakery"]),
    ("craft", "a librarian organizes books", "a curator organizes", " exhibits", [" crops", " engines", " harbors"]),
    ("craft", "a tailor stitches garments", "a cobbler repairs", " shoes", [" clocks", " violins", " roofs"]),
    ("craft", "a farmer tends crops", "a shepherd tends", " sheep", [" ships", " trains", " furnaces"]),
    ("craft", "a journalist writes articles", "a cartographer draws", " maps", [" loaves", " sails", " locks"]),
    ("craft", "a dentist cares for teeth", "an optometrist cares for", " eyes", [" ears", " bones", " lungs"]),
    ("craft", "a conductor leads an orchestra", "a captain leads a", " crew", [" choir", " kiln", " orchard"]),
    ("craft", "a florist arranges flowers", "a jeweler crafts", " rings", [" bricks", " tires", " barrels"]),
    ("craft", "a surgeon operates in a hospital", "a judge presides in a", " courtroom", [" garage", " kitchen", " hangar"]),
    ("craft", "a weaver works at a loom", "a printer works at a", " press", [" well", " mast", " kiln"]),
    ("craft", "a gardener prunes hedges", "a barber trims", " hair", [" timber", " sails", " wire"]),
    # 4. Antonyms in context (16)
    ("antonym", "generous is the opposite of stingy", "ancient is the opposite of", " modern", [" dusty", " heavy", " hollow"]),
    ("antonym", "expand is the opposite of shrink", "ascend is the opposite of", " descend", [" wander", " pause", " circle"]),
    ("antonym", "transparent is the opposite of opaque", "fragile is the opposite of", " sturdy", [" narrow", " silent", " smooth"]),
    ("antonym", "scarcity is the opposite of abundance", "chaos is the opposite of", " order", [" noise", " speed", " winter"]),
    ("antonym", "brave is the opposite of timid", "noisy is the opposite of", " quiet", [" tall", " sharp", " sweet"]),
    ("antonym", "victory is the opposite of defeat", "arrival is the opposite of", " departure", [" ticket", " bridge", " schedule"]),
    ("antonym", "shallow is the opposite of deep", "narrow is the opposite of", " wide", [" dark", " soft", " rough"]),
    ("antonym", "rigid is the opposite of flexible", "dull is the opposite of", " sharp", [" wet", " cold", " heavy"]),
    ("antonym", "permanent is the opposite of temporary", "public is the opposite of", " private", [" empty", " distant", " slow"]),
    ("antonym", "create is the opposite of destroy", "accept is the opposite of", " reject", [" borrow", " follow", " listen"]),
    ("antonym", "dawn is the opposite of dusk", "summer is the opposite of", " winter", [" harvest", " morning", " harbor"]),
    ("antonym", "innocent is the opposite of guilty", "hollow is the opposite of", " solid", [" round", " warm", " bright"]),
    ("antonym", "simple is the opposite of complex", "bitter is the opposite of", " sweet", [" loud", " green", " steep"]),
    ("antonym", "friend is the opposite of foe", "host is the opposite of", " guest", [" guard", " clerk", " pilot"]),
    ("antonym", "urban is the opposite of rural", "interior is the opposite of", " exterior", [" upward", " wooden", " coastal"]),
    ("antonym", "wax is the opposite of wane", "inhale is the opposite of", " exhale", [" sleep", " whisper", " shiver"]),
    # 5. Habitat / Shelter (12)
    ("habitat", "a hive is the home of bees", "a burrow is the home of", " rabbits", [" eagles", " whales", " horses"]),
    ("habitat", "a nest shelters a bird", "a den shelters a", " fox", [" trout", " beetle", " swan"]),
    ("habitat", "a stable houses horses", "a kennel houses", " dogs", [" owls", " frogs", " crabs"]),
    ("habitat", "a coop shelters chickens", "a barn shelters", " cattle", [" sharks", " gulls", " wasps"]),
    ("habitat", "a web is spun by a spider", "a cocoon is spun by a", " caterpillar", [" lizard", " salmon", " badger"]),
    ("habitat", "a reef shelters coral fish", "a canopy shelters tree", " monkeys", [" whales", " moles", " camels"]),
    ("habitat", "an anthill houses ants", "a lodge houses", " beavers", [" hawks", " dolphins", " goats"]),
    ("habitat", "a pasture feeds cattle", "a pond shelters", " frogs", [" camels", " lions", " owls"]),
    ("habitat", "a hangar shelters airplanes", "a garage shelters", " cars", [" ships", " trains", " kites"]),
    ("habitat", "a harbor shelters boats", "a depot shelters", " trains", [" birds", " tents", " rafts"]),
    ("habitat", "a greenhouse shelters plants", "an aquarium shelters", " fish", [" horses", " wolves", " bats"]),
    ("habitat", "a silo stores grain", "a cellar stores", " wine", [" clouds", " wind", " stars"]),
    # 6. Lifecycle / Growth (10)
    ("young", "a calf grows into a cow", "a foal grows into a", " horse", [" sheep", " goat", " wolf"]),
    ("young", "a caterpillar turns into a butterfly", "a tadpole turns into a", " frog", [" snake", " turtle", " robin"]),
    ("young", "a kitten grows into a cat", "a puppy grows into a", " dog", [" bear", " deer", " duck"]),
    ("young", "a cub grows into a bear", "a lamb grows into a", " sheep", [" horse", " eagle", " shark"]),
    ("young", "an acorn grows into an oak", "a bulb grows into a", " tulip", [" pebble", " feather", " cloud"]),
    ("young", "a chick grows into a hen", "a duckling grows into a", " duck", [" owl", " crab", " goat"]),
    ("young", "a fawn grows into a deer", "a piglet grows into a", " pig", [" fox", " swan", " seal"]),
    ("young", "a sapling grows into a tree", "a seedling grows into a", " plant", [" rock", " river", " brick"]),
    ("young", "a joey grows into a kangaroo", "an owlet grows into an", " owl", [" otter", " ant", " eel"]),
    ("young", "a cygnet grows into a swan", "a gosling grows into a", " goose", [" hawk", " wolf", " crab"]),
    # 7. Cause -> Effect / Protection (12)
    ("cause", "a dam holds back a river", "a levee holds back a", " flood", [" breeze", " drought", " shadow"]),
    ("cause", "a drought dries out the soil", "a frost chills the", " air", [" flame", " desert", " furnace"]),
    ("cause", "a spark can start a fire", "a seed can grow into a", " tree", [" rock", " cloud", " river"]),
    ("cause", "a key unlocks a door", "a password unlocks an", " account", [" envelope", " orchard", " anchor"]),
    ("cause", "an umbrella shields from rain", "sunglasses shield from", " glare", [" snow", " wind", " mud"]),
    ("cause", "a helmet protects the head", "a glove protects the", " hand", [" knee", " ankle", " shoulder"]),
    ("cause", "a vaccine prevents disease", "a fuse prevents electrical", " overload", [" rain", " echo", " rust"]),
    ("cause", "exercise builds muscle", "study builds", " knowledge", [" timber", " gravel", " smoke"]),
    ("cause", "yeast makes dough rise", "heat makes mercury", " expand", [" freeze", " sink", " rust"]),
    ("cause", "friction slows a sliding box", "gravity pulls a falling", " stone", [" cloud", " ray", " echo"]),
    ("cause", "a lighthouse warns ships of rocks", "a siren warns drivers of", " danger", [" noon", " harvest", " tide"]),
    ("cause", "a bandage covers a cut", "a lid covers a", " pot", [" road", " cloud", " tree"]),
    # 8. Material -> Product (10)
    ("material", "flour is baked into bread", "grapes are pressed into", " wine", [" wool", " salt", " glass"]),
    ("material", "cotton is spun into cloth", "wood pulp is pressed into", " paper", [" iron", " tile", " brass"]),
    ("material", "sand is melted into glass", "ore is smelted into", " metal", [" silk", " chalk", " soap"]),
    ("material", "milk is churned into butter", "cream is frozen into", " ice", [" flour", " clay", " coal"]),
    ("material", "wool is knitted into a sweater", "leather is stitched into a", " boot", [" window", " kettle", " mirror"]),
    ("material", "clay is fired into brick", "limestone is ground into", " cement", [" linen", " honey", " cider"]),
    ("material", "timber is milled into planks", "wheat is ground into", " flour", [" oil", " glass", " tin"]),
    ("material", "cocoa is blended into chocolate", "olives are pressed into", " oil", [" chalk", " wool", " ash"]),
    ("material", "wax is molded into a candle", "bronze is cast into a", " bell", [" loaf", " leaf", " cloud"]),
    ("material", "rubber is molded into a tire", "steel is forged into a", " blade", [" pillow", " basket", " quilt"]),
    # 9. Organ / System -> Function (10)
    ("organ", "lungs draw in air", "the heart pumps", " blood", [" light", " sound", " salt"]),
    ("organ", "eyes sense light", "ears sense", " sound", [" color", " weight", " taste"]),
    ("organ", "roots anchor a tree", "bones support a", " body", [" cloud", " river", " flame"]),
    ("organ", "leaves capture sunlight", "gills extract", " oxygen", [" gravel", " sugar", " frost"]),
    ("organ", "teeth chew food", "the stomach digests", " meals", [" air", " sound", " ink"]),
    ("organ", "muscles move limbs", "nerves carry", " signals", [" bricks", " water", " sand"]),
    ("organ", "skin shields the body", "bark shields a", " trunk", [" lake", " hill", " bell"]),
    ("organ", "the nose detects scents", "the tongue detects", " flavors", [" shadows", " echoes", " heights"]),
    ("organ", "feathers insulate a bird", "fur insulates a", " fox", [" trout", " crab", " snail"]),
    ("organ", "fins steer a fish", "wings lift a", " bird", [" mole", " clam", " worm"]),
    # 10. Measurement / Domain (10)
    ("unit", "meters measure length", "kilograms measure", " mass", [" time", " angle", " pitch"]),
    ("unit", "seconds measure time", "degrees measure", " temperature", [" weight", " speed", " depth"]),
    ("unit", "liters measure volume", "hectares measure", " area", [" noise", " light", " force"]),
    ("unit", "knots measure ship speed", "decibels measure", " loudness", [" height", " warmth", " width"]),
    ("unit", "volts measure electrical potential", "watts measure", " power", [" mass", " length", " odor"]),
    ("unit", "carats weigh gemstones", "reams count", " paper", [" water", " wind", " glass"]),
    ("unit", "fathoms measure ocean depth", "miles measure road", " distance", [" color", " taste", " tone"]),
    ("unit", "hertz measures frequency", "lumens measure", " brightness", [" weight", " speed", " salt"]),
    ("unit", "calories measure energy", "pascals measure", " pressure", [" length", " time", " shade"]),
    ("unit", "dozens count eggs", "centuries count", " years", [" miles", " drops", " grams"]),
]


def gen_analogical_transfer(n_items: int, length_tier: str, seed: int = 42) -> List[TaskItem]:
    """
    Zero-cycling pure-prose relational analogy transfer (128 unique analogies, 8 prose frames).
    """
    rng = random.Random(seed + 1818 + LENGTH_TIERS[length_tier])
    target_tokens = LENGTH_TIERS[length_tier]
    items: List[TaskItem] = []

    stems = [
        "In the same way that {ab}, {cd}",
        "Just as {ab}, so too {cd}",
        "Much like how {ab}, {cd}",
        "Comparing the two examples, just as {ab}, {cd}",
        "By the same logic that {ab}, {cd}",
        "Following the same pattern where {ab}, {cd}",
        "In parallel with how {ab}, {cd}",
        "To put it simply, just as {ab}, {cd}",
    ]
    openings = [
        "During the seminar, the instructor illustrated functional pairs, noting first how {o_ab}.",
        "In the study guide, each chapter opened with everyday comparisons such as how {o_ab}.",
        "While reviewing concepts aloud, the tutor pointed out that {o_ab}.",
        "The textbook used concrete analogies throughout, starting with the observation that {o_ab}.",
    ]

    for i in range(n_items):
        rel, ab, cd, gold, dists = _ANALOGY_ITEMS[i % len(_ANALOGY_ITEMS)]
        other_idx = (i + 37) % len(_ANALOGY_ITEMS)
        _, o_ab, _, _, _ = _ANALOGY_ITEMS[other_idx]
        opening = openings[i % len(openings)].format(o_ab=o_ab)
        closing = stems[i % len(stems)].format(ab=ab, cd=cd)

        prompt = weave_clues_into_narrative(
            opening=opening,
            clues=[],
            closing=closing,
            target_tokens=target_tokens,
            rng=rng,
            forbidden=[gold.strip(), *(d.strip() for d in dists)],
        )
        items.append(
            TaskItem(
                task_name="analogical_transfer",
                family="world",
                item_id=i,
                length_tier=length_tier,
                prompt=prompt,
                gold=gold,
                distractors=list(dists),
                metadata={"relation": rel},
            )
        )
    return items
